from src.methods_pack.cov_reconstruct import sample_covariance
from src.models_pack.parent_model import ParentModel
from src.system_model import SystemModel
import torch
import torch.nn as nn
from src.utils import build_phi, hermitian_proj, psd_proj, svt, toeplitz_proj
from src.methods_pack.music import MUSIC
from src.methods_pack.esprit import ESPRIT
from src.metrics.criterions import set_criterions, RMSPELoss


class PC_DUNES(ParentModel):
    def __init__(self, system_model: SystemModel, criterion, num_iterations: int, subspace_method: str, mu=1, rho=1, use_matrix_mu: bool = False,
                 model_order_estimation: str = None, lambda_order: float = 0.1, issm_l_eval: int = 2):
        super().__init__(system_model)

        self.num_iter = num_iterations
        self.model_order_estimation = model_order_estimation
        self.issm_l_eval = issm_l_eval
        self.subspace_method = self.get_model_based_method(subspace_method, system_model,
                                                           model_order_estimation=model_order_estimation,
                                                           issm_l_eval=issm_l_eval)
        self.test_subspace_method =  self.subspace_method
        self.lambda_order = lambda_order

        if lambda_order > 0 and model_order_estimation is not None:
            self.subspace_method.order_loss_in_eval = True

        phi_0 = build_phi(self.system_model.array).to(torch.complex64)  # (|S|, |U|)
        self.register_buffer("phi_0", phi_0)

        self.criterion = set_criterions(criterion, self.system_model.array)[0]

        self.test_criterion = self.criterion
        self.test_iterations = self.num_iter

        self.U = self.phi_0.shape[1]  # |U|

        # mask diagonal  (P = Φᴴ Φ) → 1-D of length |U|²
        phi0_H = self.phi_0.transpose(-2, -1).conj()  # (|U|, |S|)
        m = (phi0_H @ self.phi_0).diag()  # (|U|,)
        P = (m[:, None] * m[None, :]).reshape(-1).to(torch.float32)   # (|U|²,)
        self.register_buffer("P", P)

        # ---- Learned parameters ----
        self.rho_m = nn.Parameter(rho * torch.ones(self.num_iter, P.numel()))
        self.rho_r = nn.Parameter(rho * torch.ones(self.num_iter, P.numel()))
        self.tau = nn.Parameter((mu/rho) * torch.ones(self.num_iter, self.U))

        if use_matrix_mu:
            self.mu_u = nn.Parameter(torch.ones(self.num_iter, self.U, self.U))
            self.mu_v = nn.Parameter(torch.ones(self.num_iter, self.U, self.U))
        else:
            self.mu_u = nn.Parameter(torch.ones(self.num_iter))
            self.mu_v = nn.Parameter(torch.ones(self.num_iter))


    def get_learned_covariance(self, x: torch.Tensor, phase="train", input_cov: torch.Tensor = None) -> torch.Tensor:
        """
        Reconstruct covariance matrix using ADMM.

        Parameters
        ----------
        x : torch.Tensor
            Input signal tensor of shape (B, N, T).
        phase : str
            'train' or 'test' to control number of iterations.
        input_cov : torch.Tensor, optional
            If provided, use this covariance matrix instead of computing sample covariance.
            Shape: (B, N, N). Useful for injecting externally calibrated covariance (e.g., from SSN).

        Returns
        -------
        torch.Tensor
            Reconstructed covariance matrix.
        """
        B = x.shape[0]
        U = self.U
        cdtype = torch.complex64  # compute dtype
        rdtype = torch.float32  # real dtype for P/rhos
        dev = x.device
        if x.dtype != cdtype:
            x = x.to(dtype=cdtype)

        phi = self.phi_0.to(dev, cdtype)  # (|S|, |U|)
        phi_H = phi.transpose(-2, -1).conj()  # (|U|, |S|)

        # Use provided covariance or compute sample covariance
        if input_cov is not None:
            R_cal = input_cov.to(dtype=cdtype)
        else:
            R_cal = sample_covariance(x).to(dtype=cdtype)

        # ------------------------------------------------------------
        # measured part  Φᴴ Rₓₓ Φ  →  (B,|U|,|U|)
        # ------------------------------------------------------------

        tmp = torch.matmul(R_cal, phi)  # (B,|S|,|S|) @ (|S|,|U|) → (B,|S|,|U|)
        meas = torch.matmul(phi_H, tmp)  # (|U|,|S|) @ (B,|S|,|U|) → (B,|U|,|U|)
        vec_meas = meas.reshape(B, -1)  # (B, |U|²)

        # ------------------------------------------------------------
        # initial variables  (B,|U|,|U|)
        # ------------------------------------------------------------
        R = hermitian_proj(meas)
        S = R.clone()
        T = toeplitz_proj(R)
        Udual = torch.zeros_like(R)
        Vdual = torch.zeros_like(R)

        # ------------------------------------------------------------
        # ADMM iterations
        # ------------------------------------------------------------

        num_iter = self.test_iterations if phase == "test" else self.num_iter

        P = self.P.to(dev, rdtype)

        for k in range(num_iter):
            # R-update  (diagonal solve, batched)
            rhs = vec_meas + self.rho_r[k] * (S - Udual + T - Vdual).reshape(B, -1)

            inv_coeff = 1.0 / (P + 2 * self.rho_m[k])
            inv_coeff = inv_coeff.expand(B, -1)

            vec_R = inv_coeff * rhs
            R = vec_R.view(B, U, U)

            # S-update  (SVT)
            Z = R + Udual
            S = svt(Z, self.tau[k])

            # T-update  (Herm-Toeplitz-PSD)
            Wtmp = R + Vdual
            T = psd_proj(toeplitz_proj(hermitian_proj(Wtmp)))

            # dual ascent
            Udual += self.mu_u[k] * (R - S)
            Vdual += self.mu_v[k] * (R - T)

        return T

    def forward(self, x: torch.Tensor, num_sources: int, phase='train'):
        R = self.get_learned_covariance(x, phase)
        if phase == "train":
            doa_prediction, sources_estimation, order_loss  = self.subspace_method(R, num_sources)
        elif phase == "test":
            doa_prediction, sources_estimation, order_loss = self.test_subspace_method(R, num_sources)
        else:
            raise NotImplementedError(f"Unknown phase {phase}")

        return doa_prediction, sources_estimation, order_loss

    def training_step(self, batch):
        x, sources_num, angles = self._prepare_batch(batch)
        if isinstance(self.criterion, RMSPELoss):
            doa_prediction, _, order_loss = self(x, sources_num)
            loss = self.criterion(doa_prediction, angles)
            if order_loss is not None:
                loss = loss + self.lambda_order * order_loss
        else:
            Rx = sample_covariance(x)
            R = self.get_learned_covariance(x)
            mu = torch.mean(self.tau[-1]) * torch.mean(self.rho_m[-1])
            loss = self.criterion(R, Rx, mu)

        return loss

    @torch.no_grad()
    def validation_step(self, batch):
        return self.training_step(batch)

    @torch.no_grad()
    def test_step(self, batch):
        x, sources_num, angles = self._prepare_batch(batch)
        if isinstance(self.test_criterion, RMSPELoss):
            doa_prediction, source_estimation, _ = self(x, sources_num, phase='test')
            loss = self.test_criterion(doa_prediction, angles)
            if source_estimation is not None:
                acc = torch.sum(source_estimation == sources_num * torch.ones_like(source_estimation).float()).item()
                return (loss, acc)
        else:
            Rx = sample_covariance(x)
            R = self.get_learned_covariance(x, phase='test')
            mu = torch.mean(self.tau[-1]) * torch.mean(self.rho_r[-1]).item()
            loss = self.test_criterion(R, Rx, mu)
        return loss

    @staticmethod
    def get_model_based_method(method_name: str, system_model: SystemModel,
                               model_order_estimation: str = None, issm_l_eval: int = 2):
        """
        Parameters
        ----------
        method_name(str): the method to use - music_1d, music_2d, root_music, esprit...
        system_model(SystemModel) : the system model to use as an argument to the method class.
        model_order_estimation(str): optional number-of-sources estimator
            ("sorte"/"issm"/"mdl"/"aic") -- forwarded to ESPRIT only.
        issm_l_eval(int): ISSM invariances at eval time -- forwarded to ESPRIT only.

        Returns
        -------
        an instance of the method.
        """
        if method_name.lower().endswith("music"):
            return MUSIC(system_model=system_model, estimation_parameter="angle")
        if method_name.lower().endswith("esprit"):
            return ESPRIT(system_model, model_order_estimation=model_order_estimation,
                          issm_l_eval=issm_l_eval)

    def set_test_criteria(self, test_criterion):
        if isinstance(test_criterion, nn.Module):
            self.test_criterion = test_criterion
        else:
            self.test_criterion = \
                set_criterions(test_criterion, self.system_model.array)[0]

    def set_num_test_iterations(self, num_iter: int) -> None:
        if num_iter <= self.get_max_iterations():
            self.test_iterations = num_iter

    def get_max_iterations(self):
        return self.rho_m.shape[0]

    def set_test_subspace_method(self, subspace_method):
        self.test_subspace_method = self.get_model_based_method(
            subspace_method, self.system_model,
            model_order_estimation=self.model_order_estimation, issm_l_eval=self.issm_l_eval)
