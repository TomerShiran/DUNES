"""
DUNES: Deep UNfolded covariance Estimation and Source enumeration
"""

from enum import Enum
from typing import Literal

import torch
import torch.nn as nn

from src.models_pack.parent_model import ParentModel
from src.models_pack.subspacenet_v2 import SubspaceNet_V2
from src.models_pack.PC_DUNES import PC_DUNES
from src.methods_pack.cov_reconstruct import sample_covariance
from src.system_model import SystemModel
from src.metrics.criterions import (
    set_criterions,
    RMSPELoss,
    LogEuclideanCovarianceLoss,
    SubspaceGeodesicCovarianceLoss,
)
from src.methods_pack.music import MUSIC


class TrainingMode(Enum):
    SSN_ONLY = "ssn_only"
    PC_DUNES_ONLY = "pc_dunes_only"
    COMBINED = "combined"
    SSN_RMSPE = "ssn_rmspe"


class DUNES(ParentModel):
    """Combined SubspaceNet + PC_DUNES model with configurable training pipeline.

    Parameters
    ----------
    system_model : SystemModel
        The system model containing array and signal parameters.
    ssn_tau : int
        Number of auto-correlation lags for SubspaceNet.
    ssn_diff_method : str
        Differentiable subspace method for SSN.
    pc_dunes_num_iterations : int
        Number of ADMM iterations for PC_DUNES.
    pc_dunes_subspace_method : str
        Subspace method for PC_DUNES DoA estimation.
    training_mode : str
        Training mode: 'ssn_only', 'pc_dunes_only', 'combined', or 'ssn_rmspe'.
    mu, rho : float
        ADMM parameters for PC_DUNES.
    model_order_estimation : str, optional
        Number-of-sources estimator ("sorte"/"issm"/"mdl"/"aic"). When set, the
        ESPRIT subspace step also emits a CE order-regularization term, weighted
        by ``lambda_order`` during the PC_DUNES training phases.
    issm_l_eval : int
        ISSM invariances at eval time (L=1 detects up to U-2 sources).
    ssn_output_scale : str
        Scale of the SSN-stage covariance handed to PC_DUNES (and to the ``ssn`` probe
        stage), see ``get_ssn_covariance``. "none" (default): the raw SSN output.
        "sample_trace": rescaled per sample to the trace of the sample covariance.
    """

    def __init__(
        self,
        system_model: SystemModel,
        ssn_tau: int = 8,
        ssn_diff_method: str = "music",
        pc_dunes_num_iterations: int = 10,
        pc_dunes_subspace_method: str = "esprit",
        training_mode: Literal["ssn_only", "pc_dunes_only", "combined", "ssn_rmspe"] = "combined",
        mu: float = 1.0,
        rho: float = 1.0,
        lambda_order: float = 0.1,
        ssn_covmatch_alpha: float = 0.0,
        ssn_covmatch_sigma2: float = None,
        ssn_covmatch_loss: Literal["log_euclidean", "subspace_geodesic"] = "log_euclidean",
        ssn_covmatch_signal_power: float = None,
        # Legacy key: older saved run configs carry ``ssn_version: "v2"``. Accepted
        # (and ignored) so their checkpoints still load; any other value is an error.
        ssn_version: str = None,
        # SubspaceNet_V2 parameters
        ssn_norm_type: str = "l2",
        ssn_use_skip: bool = True,
        ssn_use_extra_layers: bool = False,
        ssn_use_batchnorm: bool = False,
        ssn_dropout_p: float = 0.15,
        ssn_skip_alpha: float = 0.1,
        use_matrix_mu: bool = False,
        model_order_estimation: str = None,
        issm_l_eval: int = 2,
        ssn_output_scale: Literal["none", "sample_trace"] = "none",
    ):
        super().__init__(system_model)

        if ssn_output_scale not in ("none", "sample_trace"):
            raise ValueError(f"DUNES: unknown ssn_output_scale '{ssn_output_scale}'. "
                             f"Expected 'none' or 'sample_trace'.")
        self.ssn_output_scale = ssn_output_scale
        self.lambda_order = lambda_order
        self.ssn_covmatch_alpha = ssn_covmatch_alpha

        # Initialize SubspaceNet_V2 (the only SSN backbone DUNES supports)
        if ssn_version not in (None, "v2"):
            raise ValueError(f"DUNES: unsupported legacy ssn_version '{ssn_version}' "
                             f"(DUNES always uses SubspaceNet_V2)")
        self.ssn = SubspaceNet_V2(
            tau=ssn_tau,
            diff_method=ssn_diff_method,
            system_model=system_model,
            field_type="Far",
            eigen_regularization_weight=0,
            criterion="rmspe",
            norm_type=ssn_norm_type,
            use_skip=ssn_use_skip,
            use_extra_layers=ssn_use_extra_layers,
            use_batchnorm=ssn_use_batchnorm,
            dropout_p=ssn_dropout_p,
            skip_alpha=ssn_skip_alpha,
        )

        # Initialize PC_DUNES (SSN provides calibrated covariance via input_cov parameter)
        self.pc_dunes = PC_DUNES(
            system_model=system_model,
            criterion="rmspe",
            num_iterations=pc_dunes_num_iterations,
            subspace_method=pc_dunes_subspace_method,
            mu=mu,
            rho=rho,
            use_matrix_mu=use_matrix_mu,
            model_order_estimation=model_order_estimation,
            lambda_order=lambda_order,
            issm_l_eval=issm_l_eval,
        )

        # Loss functions
        self.ssn_criterion = set_criterions(
            "music_spectrum_loss",
            system_model.array,
            system_model.dist_array_elems["NarrowBand"]
        )[0]
        self.rmspe_criterion = RMSPELoss()
        self.test_criterion = RMSPELoss()

        self._covmatch_loss_name = ssn_covmatch_loss
        if ssn_covmatch_loss == "subspace_geodesic":
            self._sigma2 = None
            self._signal_power = None
            self.covmatch_criterion = SubspaceGeodesicCovarianceLoss(
                array=system_model.array,
                array_elements_distance=system_model.dist_array_elems["NarrowBand"],
                reduction="sum",
            )
        elif ssn_covmatch_loss == "log_euclidean":
            self._sigma2 = self._compute_sigma2(system_model, ssn_covmatch_sigma2)
            self._signal_power = self._compute_signal_power(system_model, ssn_covmatch_signal_power)
            self.covmatch_criterion = LogEuclideanCovarianceLoss(
                array=system_model.array,
                array_elements_distance=system_model.dist_array_elems["NarrowBand"],
                sigma2=self._sigma2,
                signal_power=self._signal_power,
                eps_trace=1e-8,
                eps_log=1e-6,
                eps_eig=1e-8,
                reduction="sum",
            )
        else:
            raise ValueError(
                f"DUNES: unknown ssn_covmatch_loss '{ssn_covmatch_loss}'. "
                f"Expected 'log_euclidean' or 'subspace_geodesic'."
            )

        # Set training mode
        self._training_mode = None
        self.set_training_mode(training_mode)

        # MUSIC for SSN-only evaluation on physical array
        self._ssn_music = None
        self._init_ssn_music()

        # Evaluation mode flag: False = full pipeline (PC_DUNES), True = SSN-only (MUSIC on physical array)
        self._eval_ssn_only = False

    def _compute_sigma2(self, system_model: SystemModel, provided_sigma2: float = None) -> float:
        """Return the physical noise variance σ² (noise_power config field, default 1.0)."""
        if provided_sigma2 is not None:
            return provided_sigma2
        return float(getattr(system_model.params, 'noise_power', 1.0))

    def _compute_signal_power(self, system_model: SystemModel, provided_signal_power: float = None) -> float:
        """
        Return per-source signal power p used to build the log-Euclidean target.

        If a value is provided (via config), use it directly so the target SNR
        (≈ p·gain / σ²) becomes a free hyperparameter decoupled from the nominal
        data SNR. Otherwise fall back to the SNR-derived value p = SNR_linear × σ²
        (legacy behavior; range SNR uses the lower bound).
        """
        if provided_signal_power is not None:
            return float(provided_signal_power)
        noise_power = float(getattr(system_model.params, 'noise_power', 1.0))
        snr = system_model.params.snr
        snr_db = snr[0] if isinstance(snr, tuple) else snr
        snr_linear = 10 ** (snr_db / 10)
        return snr_linear * noise_power

    def set_training_mode(self, mode: Literal["ssn_only", "pc_dunes_only", "combined", "ssn_rmspe"]):
        """Set training mode and freeze/unfreeze appropriate parameters."""
        if isinstance(mode, str):
            mode = TrainingMode(mode.lower())

        self._training_mode = mode

        if mode == TrainingMode.SSN_ONLY:
            self._freeze_pc_dunes()
            self._unfreeze_ssn()
        elif mode == TrainingMode.PC_DUNES_ONLY:
            self._freeze_ssn()
            self._unfreeze_pc_dunes()
        elif mode == TrainingMode.COMBINED:
            self._unfreeze_ssn()
            self._unfreeze_pc_dunes()
        elif mode == TrainingMode.SSN_RMSPE:
            self._freeze_pc_dunes()
            self._unfreeze_ssn()

    def _freeze_ssn(self):
        for param in self.ssn.parameters():
            param.requires_grad = False

    def _unfreeze_ssn(self):
        for param in self.ssn.parameters():
            param.requires_grad = True

    def _freeze_pc_dunes(self):
        for param in self.pc_dunes.parameters():
            param.requires_grad = False

    def _unfreeze_pc_dunes(self):
        for param in self.pc_dunes.parameters():
            param.requires_grad = True

    def get_ssn_covariance(self, x: torch.Tensor) -> torch.Tensor:
        """SSN-stage covariance: the (B, N, N) matrix PC_DUNES reconstructs from.

        The ``ssn`` probe stage (src/experiment.py) reads it through here too, so
        SSN_SS_ESPRIT scores exactly the covariance PC_DUNES receives.
        With ``ssn_output_scale="sample_trace"`` the SSN output is rescaled per sample
        to the trace of the sample covariance.
        """
        R_ssn = self.ssn.get_learned_covariance(x)
        if self.ssn_output_scale == "sample_trace":
            def trace(R):
                return torch.diagonal(R, dim1=-2, dim2=-1).sum(dim=-1).real
            scale = trace(sample_covariance(x)) / trace(R_ssn)
            R_ssn = R_ssn * scale[:, None, None].to(R_ssn.dtype)
        return R_ssn

    def get_learned_covariance(self, x: torch.Tensor, phase: str = "train") -> torch.Tensor:
        """Get reconstructed covariance: X -> SSN -> PC_DUNES covariance reconstruction."""
        # Get SSN covariance (set eval mode if SSN is frozen to disable dropout)
        if self._training_mode == TrainingMode.PC_DUNES_ONLY:
            self.ssn.eval()
            with torch.no_grad():
                R_ssn = self.get_ssn_covariance(x)
        else:
            R_ssn = self.get_ssn_covariance(x)

        # Pass SSN covariance to PC_DUNES reconstruction
        R_pc_dunes = self.pc_dunes.get_learned_covariance(x, phase, input_cov=R_ssn)
        return R_pc_dunes

    def forward(self, x: torch.Tensor, num_sources: int, phase: str = "train"):
        """Forward: X -> SSN -> PC_DUNES -> subspace method -> DoA."""
        R = self.get_learned_covariance(x, phase)

        if phase == "train":
            doa_pred, src_est, order_loss = self.pc_dunes.subspace_method(R, num_sources)
        else:
            doa_pred, src_est, order_loss = self.pc_dunes.test_subspace_method(R, num_sources)

        return doa_pred, src_est, order_loss

    def training_step(self, batch):
        x, sources_num, angles = self._prepare_batch(batch)
        M = int(sources_num.item()) if torch.is_tensor(sources_num) else int(sources_num)

        if self._training_mode == TrainingMode.SSN_ONLY:
            # Train SSN with MusicSpectrumAtTrueDoALoss + optional covariance matching.
            # Raw SSN output, not get_ssn_covariance: the covmatch loss is
            # trace-normalized, so ssn_output_scale must not affect phase 1.
            Rz = self.ssn.get_learned_covariance(x)
            if (self._eval_ssn_only or self.ssn_covmatch_alpha == 0) and self.ssn_covmatch_alpha != 1:
                Un = self.ssn.diff_method.get_noise_subspace(Rz, M)
                loss_music = self.ssn_criterion(Un, angles, num_sources=M)
            else:
                loss_music = 0

            # Add covariance matching loss if alpha > 0
            if self.ssn_covmatch_alpha > 0:
                loss_covmatch = self.covmatch_criterion(Rz, angles, num_sources=M)
                loss = loss_music + self.ssn_covmatch_alpha * loss_covmatch
            else:
                loss = loss_music
            return loss

        elif self._training_mode == TrainingMode.PC_DUNES_ONLY:
            # SSN frozen (eval mode), train PC_DUNES with RMSPE
            self.ssn.eval()
            doa_pred, _, order_loss = self(x, sources_num)
            loss = self.rmspe_criterion(doa_pred, angles)
            if order_loss is not None:
                loss = loss + self.lambda_order * order_loss
            return loss

        elif self._training_mode == TrainingMode.COMBINED:
            # Train both jointly with RMSPE
            doa_pred, _, order_loss = self(x, sources_num)
            loss = self.rmspe_criterion(doa_pred, angles)
            if order_loss is not None:
                loss = loss + self.lambda_order * order_loss
            return loss

        elif self._training_mode == TrainingMode.SSN_RMSPE:
            # PC_DUNES frozen, train SSN with RMSPE on downstream task
            self.pc_dunes.eval()
            doa_pred, _, order_loss = self(x, sources_num)
            loss = self.rmspe_criterion(doa_pred, angles)
            if order_loss is not None:
                loss = loss + self.lambda_order * order_loss
            return loss

    @torch.no_grad()
    def validation_step(self, batch):
        return self.training_step(batch)

    @torch.no_grad()
    def test_step(self, batch):
        """
        Evaluate model performance.

        Behavior controlled by `_eval_ssn_only` flag:
        - False (default): Full pipeline (SSN -> PC_DUNES -> subspace method)
        - True: SSN-only (SSN -> MUSIC on physical sparse array)

        Use `set_eval_mode()` to switch between evaluation modes.
        """
        if self._eval_ssn_only:
            return self._test_ssn_only(batch)
        else:
            return self._test_full_pipeline(batch)

    def _test_full_pipeline(self, batch):
        """Evaluate full pipeline: SSN -> PC_DUNES -> subspace method."""
        x, sources_num, angles = self._prepare_batch(batch)
        doa_pred, src_est, _ = self(x, sources_num, phase='test')
        loss = self.test_criterion(doa_pred, angles)

        if src_est is not None:
            acc = torch.sum(src_est == sources_num * torch.ones_like(src_est).float()).item()
            return (loss, acc)
        return loss

    def _test_ssn_only(self, batch):
        """Evaluate SSN output directly with MUSIC on the physical sparse array."""
        x, sources_num, angles = self._prepare_batch(batch)
        M = int(sources_num.item()) if torch.is_tensor(sources_num) else int(sources_num)

        # Get covariance directly from SSN (not through PC_DUNES)
        Rz = self.ssn.get_learned_covariance(x)

        # Apply MUSIC on physical array
        doa_pred, _, _ = self._ssn_music.forward(Rz, M)

        # Compute loss
        loss = self.test_criterion(doa_pred, angles)
        return loss

    def set_eval_mode(self, ssn_only: bool):
        """
        Set evaluation mode for test_step().

        Args:
            ssn_only: If True, evaluate SSN output with MUSIC on physical array.
                      If False, evaluate full pipeline (SSN -> PC_DUNES -> subspace method).
        """
        self._eval_ssn_only = ssn_only

    def _init_ssn_music(self):
        """Initialize MUSIC for SSN-only evaluation on physical array."""
        if not hasattr(self, '_ssn_music') or self._ssn_music is None:
            self._ssn_music = MUSIC(
                system_model=self.system_model,
                estimation_parameter="angle",
                use_virtual_array_for_sparse=False  # Use physical array
            )

    def set_test_criteria(self, test_criterion):
        if isinstance(test_criterion, nn.Module):
            self.test_criterion = test_criterion
        else:
            self.test_criterion = set_criterions(test_criterion, self.system_model.array)[0]

    def set_num_test_iterations(self, num_iter: int):
        self.pc_dunes.set_num_test_iterations(num_iter)

    def set_test_subspace_method(self, method: str):
        self.pc_dunes.set_test_subspace_method(method)

    def get_max_iterations(self):
        return self.pc_dunes.get_max_iterations()

    def get_model_file_name(self):
        M = str(self.system_model.params.M).replace(' ', '-')
        snr = str(self.system_model.params.snr).replace(' ', '-')
        return (
            f"{self._get_name()}_"
            f"N={self.system_model.params.N}_"
            f"M={M}_"
            f"T={self.system_model.params.T}_"
            f"{self.system_model.params.signal_type}_"
            f"SNR={snr}_"
            f"{self.system_model.params.field_type}_field_"
            f"{self.system_model.params.signal_nature}_"
            f"eta={self.system_model.params.eta}_"
            f"sv_var={self.system_model.params.sv_noise_var}"
        )
