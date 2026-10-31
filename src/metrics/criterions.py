"""Loss functions and evaluation criteria.

Based on Subspace-Net (D. H. Shmuel, 2021).

* RMSPELoss: root-mean-square periodic DoA error with Hungarian source pairing.
* matched_errors / per_sample_rmspe: the paired per-source errors behind RMSPELoss.
* MusicSpectrumAtTrueDoALoss: SSN pre-training loss (MUSIC spectrum at the true DoAs).
* LogEuclideanCovarianceLoss / SubspaceGeodesicCovarianceLoss: covariance-matching losses.
* EigenRegularizationLoss: eigenvalue-threshold regularization.
* set_criterions: build criteria from their config names.
"""

import numpy as np
import torch.nn as nn
import torch
from typing import List

from src.utils import device
from scipy.optimize import linear_sum_assignment


class RMSPELoss(nn.Module):
    """Root Mean Square Periodic Error (RMSPE) loss function.
    This loss function calculates the RMSPE between the predicted values and the target values.
    The predicted values and target values are expected to be in radians.

    Args:
        None

    Attributes:
        None

    Methods:
        forward(doa_predictions: torch.Tensor, doa: torch.Tensor) -> torch.Tensor:
            Computes the RMSPE loss between the predictions and target values.

    Example:
        criterion = RMSPELoss()
        predictions = torch.tensor([0.5, 1.2, 2.0])
        targets = torch.tensor([0.8, 1.5, 1.9])
        loss = criterion(predictions, targets)
    """

    def __init__(self):
        super(RMSPELoss, self).__init__()

    def forward(self, doa_predictions: torch.Tensor, doa_targets: torch.Tensor):
        """
        Compute the RMSPE loss between the predictions and target values.
        The forward method takes two input tensors: doa_predictions and doa,
        and possibly distance_predictions and distance.
        The predicted values and target values are expected to be in radians for the DOA values.
        The method iterates over the batch dimension and calculates the RMSPE loss for each sample in the batch.
        It utilizes the permute_prediction function to generate all possible permutations of the predicted values
        to consider all possible alignments. For each permutation, it calculates the error between the prediction
        and target values, applies modulo pi to ensure the error is within the range [-pi/2, pi/2], and then calculates the RMSE.
        The minimum RMSE value among all permutations is selected for each sample,
         including the RMSE for the distance values with the same permutation.
        Finally, the method averged the RMSE values for all samples in the batch and returns the result as the computed loss.

        Args:
            doa_predictions (torch.Tensor): Predicted values tensor of shape (batch_size, num_predictions).
            doa (torch.Tensor): Target values tensor of shape (batch_size, num_targets).
            distance_predictions (torch.Tensor): Predicted values tensor of shape (batch_size, num_predictions).
            The default value is None.
            distance (torch.Tensor): Target values tensor of shape (batch_size, num_targets).The default value is None.


        Returns:
            torch.Tensor: The computed RMSPE loss.

        Raises:
            None
        """
        B, num_sources = doa_predictions.shape

        # Compute the pairwise cost matrix for angles (B, num_sources, num_sources)
        diff_matrix_angle = self.compute_modulo_error(doa_predictions.unsqueeze(2), doa_targets.unsqueeze(1))
        cost_matrix_angle = diff_matrix_angle ** 2

        # Use the loop-based assignment
        assignments = self.batch_hungarian_assignments(cost_matrix_angle)  # shape: (B, num_sources)

        batch_indices = torch.arange(B, device=doa_predictions.device).unsqueeze(1).expand(B, num_sources)
        row_indices = torch.arange(num_sources, device=doa_predictions.device).unsqueeze(0).expand(B, num_sources)
        optimal_angle_errors = diff_matrix_angle[batch_indices, row_indices, assignments]
        rmspe_angle = torch.sqrt(torch.sum(optimal_angle_errors ** 2, dim=1) / num_sources)


        total_loss = torch.sum(rmspe_angle)
        return total_loss

    @staticmethod
    def batch_hungarian_assignments(cost_matrices):
        """
        cost_matrices: Tensor of shape (B, n, n)
        Returns:
            Tensor of shape (B, n) containing the assignment (i.e. permutation indices)
        """
        assignments = []
        B = cost_matrices.shape[0]
        for i in range(B):
            # Force a real tensor with its own storage:
            cost_matrix = cost_matrices[i].clone().detach().cpu()
            cost_np = cost_matrix.contiguous().numpy()
            _, col_ind = linear_sum_assignment(cost_np)
            assignments.append(torch.tensor(col_ind, device=cost_matrices.device))
        return torch.stack(assignments, dim=0)

    @staticmethod
    def compute_modulo_error(pred, target):
        """
        Compute the error with modulo pi so that the differences are in [-pi/2, pi/2].

        Args:
            pred (torch.Tensor): Tensor of shape (..., 1) or (..., n, 1)
            target (torch.Tensor): Tensor of shape (..., 1) or (..., 1, n)

        Returns:
            torch.Tensor: The error tensor broadcasted to shape (..., n, n) if pred and target are unsqueezed.
        """
        diff = pred - target  # Broadcasting happens here.
        diff = (diff + torch.pi / 2) % torch.pi - torch.pi / 2
        return diff


def matched_errors(doa_predictions: torch.Tensor, doa_targets: torch.Tensor) -> torch.Tensor:
    """Signed per-source errors (prediction - target) [rad], modulo pi, after the
    optimal (Hungarian) pairing RMSPELoss uses.

    ``doa_predictions`` (B, P) may hold more estimates than ``doa_targets`` (B, M)
    (P >= M, e.g. an interferer estimated as an extra source): every target gets
    its best distinct prediction and the leftover predictions are ignored.
    Returns (B, M), ordered like ``doa_targets``.
    """
    B, P = doa_predictions.shape
    M = doa_targets.shape[1]
    if P < M:
        raise ValueError(f"matched_errors: {P} predictions cannot cover {M} targets")
    diff = RMSPELoss.compute_modulo_error(doa_predictions.unsqueeze(2), doa_targets.unsqueeze(1))
    cost = (diff ** 2).detach().cpu().numpy()
    out = torch.empty(B, M, dtype=diff.dtype, device=diff.device)
    for b in range(B):
        rows, cols = linear_sum_assignment(cost[b])
        rows = torch.as_tensor(rows, device=diff.device)
        cols = torch.as_tensor(cols, device=diff.device)
        out[b, cols] = diff[b, rows, cols]
    return out


def per_sample_rmspe(doa_predictions: torch.Tensor, doa_targets: torch.Tensor) -> torch.Tensor:
    """Per-sample RMSPE [rad] with the Hungarian pairing: (B,). For P == M it equals
    RMSPELoss per sample (RMSPELoss returns the batch sum)."""
    return torch.sqrt(torch.mean(matched_errors(doa_predictions, doa_targets) ** 2, dim=1))


class MusicSpectrumAtTrueDoALoss(nn.Module):
    r"""
    MUSIC spectrum loss: minimizes ||Un^H a(theta)||  at the true DoAs.

    Accepts the noise subspace Un directly (eigendecomposition is done
    outside the loss to avoid ill-defined eigh backward for complex matrices).

    Uses the "inverse_spectrum" formulation from ShlezingerLab/AI-Subspace-Methods:
        loss = sum_over_batch_and_sources( ||Un^H a(theta_true)|| )
    """

    def __init__(
            self,
            array,
            array_elements_distance: float = 1 / 2,
            eps: float = 1e-6,
            reduction: str = "sum",
            use_virtual_array: bool = False,
    ):
        super().__init__()
        self.eps = eps
        self.reduction = reduction
        self.use_virtual_array = use_virtual_array

        if use_virtual_array:
            max_el = int(np.max(array))
            pos = torch.arange(max_el + 1, dtype=torch.float64)
        else:
            pos = torch.as_tensor(array, dtype=torch.float64)

        self.sensor_pos = pos
        self.d = array_elements_distance

    def _steering_far_field(self, theta: torch.Tensor, sensor_pos: torch.Tensor) -> torch.Tensor:
        sin_th = torch.sin(theta)
        phase = sensor_pos[:, None, None] * sin_th[None, :, :] * self.d
        A = torch.exp(-2j * torch.pi * phase)
        return A.permute(1, 0, 2)

    def forward(self, noise_subspace: torch.Tensor, doa_targets: torch.Tensor,
                num_sources: int = None) -> torch.Tensor:
        """
        Args:
            noise_subspace: (B, N, N-M) noise eigenvectors from subspace_separation
            doa_targets: (B, M) true DoA angles in radians
            num_sources: unused, kept for API compatibility
        """
        UnH = noise_subspace.conj().transpose(-1, -2)  # (B, N-M, N)

        # Steering vectors at true DOAs
        sensor_pos = self.sensor_pos.to(device=noise_subspace.device, dtype=doa_targets.dtype)
        A = self._steering_far_field(doa_targets.to(sensor_pos.dtype), sensor_pos)
        A = A.to(dtype=noise_subspace.dtype)  # (B, N, M_tgt)

        # Project steering vectors onto noise subspace
        proj = torch.matmul(UnH, A)  # (B, N-M, M_tgt)
        # torch.norm is phase-invariant — safe for complex eigh backward
        # Use norm² to avoid sqrt derivative singularity near zero
        inverse_spectrum = torch.norm(proj, dim=1)**2   # (B, M_tgt)
        # Mean over targets so loss magnitude is invariant to number of sources
        # per_sample = inverse_spectrum.mean(dim=1)  # (B,)
        per_sample = torch.sum(inverse_spectrum, dim=1)

        if self.reduction == "mean":
            return per_sample.mean()
        elif self.reduction == "sum":
            return per_sample.sum()
        else:
            return per_sample



def set_criterions(criterions_name: List[str], *args, **kwargs):
    """
    Set the loss criteria based on the criterion name.

    Parameters:
        criterions_name (List[str]): Names of the criterions.
        *args: Positional arguments passed to criterion constructors (typically array, dist).
        **kwargs: Keyword arguments passed to specific criterion constructors.
            - sigma2: Noise variance for log_euclidean_covmatch loss.

    Returns:
        criterion (nn.Module): Loss criterion for model evaluation.
        subspace_criterion (Callable): Loss criterion for subspace method evaluation.

    Raises:
        Exception: If the criterion name is not defined.
    """
    criterions = []
    criterions_name = [criterions_name] if isinstance(criterions_name, str) else criterions_name

    for name in criterions_name:
        if name.startswith("rmspe"):
            criterion = RMSPELoss()
        elif name == "music_spectrum_loss":
            criterion = MusicSpectrumAtTrueDoALoss(*args)
        elif name == "log_euclidean_covmatch":
            sigma2 = kwargs.get("sigma2", None)
            criterion = LogEuclideanCovarianceLoss(*args, sigma2=sigma2)
        elif name == "subspace_geodesic":
            criterion = SubspaceGeodesicCovarianceLoss(*args)
        else:
            raise Exception(f"criterions.set_criterions: Criterion {name} is not defined")

        criterions.append(criterion)

    if len(criterions) == 0:
        raise ValueError("At least one criterion must be used")

    return criterions


class LogEuclideanCovarianceLoss(nn.Module):
    r"""
    Log-Euclidean distance loss for covariance matching.

    Compares the learned covariance to the clean theoretical covariance
    using trace-normalized Log-Euclidean distance on the SPD manifold.

    Clean theoretical covariance:
        R_clean = p * A @ A^H + σ² * I   (p = signal_power = SNR_linear × σ²)

    Loss computation:
        1. Hermitian symmetrize: R = 0.5 * (R + R^H)
        2. Trace normalize: Rn = R / (tr(R) + eps_trace)
        3. Make SPD: Rn_spd = Rn + eps_log * I
        4. Matrix log via eigendecomposition: logm(R) = U @ diag(log(λ)) @ U^H
        5. Log-Euclidean distance: L = || logm(R_pred) - logm(R_clean) ||_F^2

    Parameters
    ----------
    array : array-like
        Physical sensor positions (indices or positions).
    array_elements_distance : float
        Element spacing, default 1/2 wavelength.
    sigma2 : float or None
        Known noise variance. If None, must be passed in forward().
    eps_trace : float
        Small constant for trace normalization stability.
    eps_log : float
        Small constant added to diagonal to ensure SPD before logm.
    eps_eig : float
        Minimum eigenvalue clamp before taking log.
    reduction : str
        How to reduce batch: 'mean', 'sum', or 'none'.
    use_virtual_array : bool
        If True, use virtual (co-array) positions.
    """

    def __init__(
        self,
        array,
        array_elements_distance: float = 1 / 2,
        sigma2: float = None,
        signal_power: float = 1.0,
        eps_trace: float = 1e-8,
        eps_log: float = 1e-6,
        eps_eig: float = 1e-8,
        reduction: str = "mean",
        use_virtual_array: bool = False,
    ):
        super().__init__()
        self.eps_trace = eps_trace
        self.eps_log = eps_log
        self.eps_eig = eps_eig
        self.reduction = reduction
        self.use_virtual_array = use_virtual_array
        self.sigma2 = sigma2
        self.signal_power = signal_power

        if use_virtual_array:
            max_el = int(np.max(array))
            pos = torch.arange(max_el + 1, dtype=torch.float64)
        else:
            pos = torch.as_tensor(array, dtype=torch.float64)

        self.register_buffer('sensor_pos', pos)
        self.d = array_elements_distance

    def _steering_far_field(self, theta: torch.Tensor, sensor_pos: torch.Tensor) -> torch.Tensor:
        """
        Build narrowband far-field steering matrix.

        Args:
            theta: DOA angles (B, M) in radians
            sensor_pos: Sensor positions (N,)

        Returns:
            A: Steering matrix (B, N, M), complex
        """
        sin_th = torch.sin(theta)  # (B, M)
        phase = sensor_pos[:, None, None] * sin_th[None, :, :] * self.d  # (N, B, M)
        A = torch.exp(-2j * torch.pi * phase)  # (N, B, M)
        return A.permute(1, 0, 2)  # (B, N, M)

    def enforce_hermitian(self, R: torch.Tensor) -> torch.Tensor:
        """
        Project matrix to be Hermitian: R = 0.5 * (R + R^H).
        """
        return 0.5 * (R + R.conj().transpose(-1, -2))

    def normalize_by_trace(self, R: torch.Tensor) -> torch.Tensor:
        """
        Trace-normalize a covariance matrix.

        Returns:
            Normalized matrix Rn = R / (tr(R) + eps_trace)
        """
        tr = torch.diagonal(R, dim1=-2, dim2=-1).sum(dim=-1)  # (B,)
        tr_real = tr.real  # (B,)
        tr_safe = tr_real + self.eps_trace  # (B,)
        return R / tr_safe[:, None, None]

    def make_spd(self, R: torch.Tensor) -> torch.Tensor:
        """
        Ensure matrix is SPD by adding eps_log * I to diagonal.
        """
        B, N, _ = R.shape
        I = torch.eye(N, device=R.device, dtype=R.dtype)
        return R + self.eps_log * I

    def matrix_log(self, R: torch.Tensor) -> torch.Tensor:
        """
        Compute matrix logarithm for Hermitian SPD matrices via eigendecomposition.

        logm(R) = U @ diag(log(λ)) @ U^H

        Args:
            R: Hermitian SPD matrix (B, N, N), complex

        Returns:
            logm(R): Matrix logarithm (B, N, N), complex
        """
        # Eigendecomposition for Hermitian matrices
        eigvals, U = torch.linalg.eigh(R)  # eigvals: (B, N), U: (B, N, N)

        # Clamp eigenvalues to ensure positivity before log
        eigvals_clamped = torch.clamp(eigvals.real, min=self.eps_eig)  # (B, N)

        # Log of eigenvalues
        log_eigvals = torch.log(eigvals_clamped)  # (B, N)

        # Reconstruct: logm(R) = U @ diag(log(λ)) @ U^H
        # Create diagonal matrix from log eigenvalues
        log_diag = torch.diag_embed(log_eigvals.to(U.dtype))  # (B, N, N)

        # logm = U @ log_diag @ U^H
        logm = torch.matmul(U, torch.matmul(log_diag, U.conj().transpose(-1, -2)))

        return logm

    def build_clean_covariance(self, A: torch.Tensor, sigma2: float, N: int, device, dtype,
                               signal_power: float = 1.0) -> torch.Tensor:
        """
        Build clean theoretical covariance from steering matrix.

        R_clean = signal_power * A @ A^H + σ² * I

        Args:
            A: Steering matrix (B, N, M)
            sigma2: Noise variance σ²
            N: Number of sensors
            device: Target device
            dtype: Target dtype
            signal_power: Per-source signal power p (= SNR_linear × σ²)

        Returns:
            R_clean: Clean theoretical covariance (B, N, N)
        """
        # Signal covariance: p * A @ A^H  (field convention: P = p * I_M)
        S = signal_power * torch.matmul(A, A.conj().transpose(-1, -2))  # (B, N, N)

        # Add noise: R_clean = S + σ² * I
        I = torch.eye(N, device=device, dtype=dtype)
        R_clean = S + sigma2 * I

        return R_clean

    def compute_log_euclidean_distance(self, R_pred: torch.Tensor, R_clean: torch.Tensor) -> torch.Tensor:
        """
        Compute Log-Euclidean distance between two covariance matrices.

        L = || logm(R_pred) - logm(R_clean) ||_F^2

        Args:
            R_pred: Predicted covariance (B, N, N)
            R_clean: Clean theoretical covariance (B, N, N)

        Returns:
            Distance per sample (B,)
        """
        log_pred = self.matrix_log(R_pred)
        log_clean = self.matrix_log(R_clean)

        diff = log_pred - log_clean  # (B, N, N)
        frob_sq = (diff.abs() ** 2).sum(dim=(-2, -1))  # (B,)

        return frob_sq

    def forward(
        self,
        cov: torch.Tensor,
        doa_targets: torch.Tensor,
        num_sources: int = None,
        sigma2: float = None,
        signal_power: float = None,
    ) -> torch.Tensor:
        """
        Compute trace-normalized Log-Euclidean covariance matching loss.

        Args:
            cov: Learned covariance matrix (B, N, N), complex
            doa_targets: Ground-truth DOA angles (B, M) in radians
            num_sources: Number of sources (defaults to doa_targets.shape[1])
            sigma2: Noise variance σ² (overrides self.sigma2 if provided)
            signal_power: Per-source signal power p (overrides self.signal_power if provided)

        Returns:
            Loss scalar (reduced) or per-sample (if reduction='none')
        """
        if num_sources is None:
            num_sources = doa_targets.shape[1]

        # Use provided values or fall back to stored values
        noise_var = sigma2 if sigma2 is not None else self.sigma2
        if noise_var is None:
            raise ValueError("sigma2 (noise variance) must be provided either at init or in forward()")
        sig_power = signal_power if signal_power is not None else self.signal_power

        B, N, _ = cov.shape

        # --- Process predicted covariance ---
        # 1. Hermitian symmetrize
        R_pred = self.enforce_hermitian(cov)
        # 2. Trace normalize
        R_pred_n = self.normalize_by_trace(R_pred)
        # 3. Make SPD
        R_pred_spd = self.make_spd(R_pred_n)

        # --- Build clean theoretical covariance ---
        # Build steering matrix at true DOAs
        sensor_pos = self.sensor_pos.to(device=cov.device, dtype=doa_targets.dtype)
        A = self._steering_far_field(doa_targets.to(sensor_pos.dtype), sensor_pos)
        A = A.to(dtype=cov.dtype)  # (B, N, M)

        # Build R_clean = signal_power * A @ A^H + σ² * I
        R_clean = self.build_clean_covariance(A, noise_var, N, cov.device, cov.dtype,
                                              signal_power=sig_power)
        # 1. Hermitian symmetrize (should already be, but ensure)
        R_clean = self.enforce_hermitian(R_clean)
        # 2. Trace normalize
        R_clean_n = self.normalize_by_trace(R_clean)
        # 3. Make SPD
        R_clean_spd = self.make_spd(R_clean_n)

        # --- Compute Log-Euclidean distance ---
        loss_per_sample = self.compute_log_euclidean_distance(R_pred_spd, R_clean_spd)  # (B,)

        # Reduce
        if self.reduction == "mean":
            return loss_per_sample.mean()
        elif self.reduction == "sum":
            return loss_per_sample.sum()
        else:
            return loss_per_sample


class SubspaceGeodesicCovarianceLoss(nn.Module):
    r"""
    Scale/SNR/amplitude-invariant covariance matching via signal subspaces.

    Instead of matching covariance *magnitudes* (as the log-Euclidean loss does),
    this loss compares the *signal subspace* of the predicted covariance to the
    signal subspace of the ideal (clean) array manifold at the true DoAs, using
    the geodesic distance on the Grassmann manifold (sum of squared principal
    angles). This is exactly the quantity the downstream MUSIC/ESPRIT consume.

    Because it operates on subspaces (eigenvectors), the loss is invariant to:
        * overall covariance scaling,
        * per-source signal power,
        * noise variance / SNR,
        * per-element amplitude attenuation (e.g. antenna-pattern gain).
    It therefore needs **only the DoAs** — no assumed signal power or σ².

    Loss computation:
        1. Build ideal steering A at true DoAs (same -j convention as the other
           covmatch losses): A = exp(-2j·π·pos·sinθ·d). Target R0 = A @ A^H.
        2. Take top-M eigenvectors of the predicted cov and of R0.
        3. principal angles θ_i = acos(σ_i(U_predᴴ U_tgt)); loss = sqrt(Σ θ_i²).

    Numerical settings (exactly mirror SubspaceRepresentationLearning.geodesic_subspace_loss):
        complex64 throughout, no diagonal perturbation before the eigendecomposition,
        and a singular-value clamp (eps_acos = 1e-7) guarding acos near +-1. Gradients
        flow through the predicted covariance and its eigendecomposition; the target
        eigendecomposition is a fixed label, detached from autograd.

    Parameters
    ----------
    array : array-like
        Physical sensor positions (indices or positions).
    array_elements_distance : float
        Element spacing, default 1/2 wavelength.
    reduction : str
        How to reduce batch: 'mean', 'sum', or 'none'. SRL uses 'mean'; within
        DUNES this is set to 'sum' so the covmatch term shares the batch
        scaling of the music-spectrum term it is added to (the per-sample value
        is identical to SRL regardless of this choice).
    use_virtual_array : bool
        If True, use virtual (co-array) positions.
    eps_acos : float
        Clamp margin keeping singular values inside (-1, 1) before acos.
    """

    def __init__(
        self,
        array,
        array_elements_distance: float = 1 / 2,
        reduction: str = "sum",
        use_virtual_array: bool = False,
        eps_acos: float = 1e-7,
    ):
        super().__init__()
        self.reduction = reduction
        self.use_virtual_array = use_virtual_array
        self.eps_acos = eps_acos

        if use_virtual_array:
            max_el = int(np.max(array))
            pos = torch.arange(max_el + 1, dtype=torch.float64)
        else:
            pos = torch.as_tensor(array, dtype=torch.float64)

        self.register_buffer('sensor_pos', pos)
        self.d = array_elements_distance

    def _steering_far_field(self, theta: torch.Tensor, sensor_pos: torch.Tensor) -> torch.Tensor:
        """Build narrowband far-field steering matrix A (B, N, M), complex."""
        sin_th = torch.sin(theta)  # (B, M)
        phase = sensor_pos[:, None, None] * sin_th[None, :, :] * self.d  # (N, B, M)
        A = torch.exp(-2j * torch.pi * phase)  # (N, B, M)
        return A.permute(1, 0, 2)  # (B, N, M)

    def _top_eigenvectors(self, R: torch.Tensor, k: int) -> torch.Tensor:
        """Top-k eigenvectors (largest eigenvalues) of Hermitian R, in complex64.

        Mirrors SubspaceRepresentationLearning.geodesic_subspace_loss: complex64
        with no diagonal perturbation. torch.linalg.eigh reads only the lower
        triangle, so no explicit Hermitian projection is applied to R.
        """
        R64 = R.to(torch.complex64)
        _, Q = torch.linalg.eigh(R64)  # ascending eigenvalues
        return Q[..., -k:]  # (B, N, k)

    def forward(
        self,
        cov: torch.Tensor,
        doa_targets: torch.Tensor,
        num_sources: int = None,
    ) -> torch.Tensor:
        """
        Args:
            cov: Predicted covariance (B, N, N), complex.
            doa_targets: Ground-truth DoA angles (B, M) in radians.
            num_sources: Number of sources (defaults to doa_targets.shape[1]).

        Returns:
            Loss scalar (reduced) or per-sample (if reduction='none').
        """
        if num_sources is None:
            num_sources = doa_targets.shape[1]
        k = num_sources

        # --- Predicted signal subspace (grad flows through cov and its eigh) ---
        U_pred = self._top_eigenvectors(cov, k)  # (B, N, k) complex64

        # --- Ideal (clean) target signal subspace at true DoAs (fixed label) ---
        sensor_pos = self.sensor_pos.to(device=cov.device, dtype=doa_targets.dtype)
        A = self._steering_far_field(doa_targets.to(sensor_pos.dtype), sensor_pos)  # (B, N, M)
        R0 = torch.matmul(A, A.conj().transpose(-1, -2))  # (B, N, N), rank M
        with torch.no_grad():
            U_tgt = self._top_eigenvectors(R0, k)  # (B, N, k) complex64

        # --- principal angles between the two subspaces ---
        M_mat = U_pred.conj().transpose(-1, -2) @ U_tgt  # (B, k, k)
        _, S, _ = torch.linalg.svd(M_mat)  # (B, k), singular values = cos(principal angles)
        S = torch.clamp(S, -1.0 + self.eps_acos, 1.0 - self.eps_acos)
        theta = torch.acos(S)  # (B, k)
        loss_per_sample = torch.sqrt((theta ** 2).sum(dim=-1))  # (B,)

        if self.reduction == "mean":
            return loss_per_sample.mean()
        elif self.reduction == "sum":
            return loss_per_sample.sum()
        else:
            return loss_per_sample


class EigenRegularizationLoss:
    EIGEN_REGULARIZATION_WEIGHT = 0

    def __init__(self, init_value=EIGEN_REGULARIZATION_WEIGHT):
        self._eigenregularization_weight = init_value

    def get_eigenregularization_weight(self):
        return self._eigenregularization_weight

    def source_estimation_accuracy(self, sources_num, source_estimation=None):
        if source_estimation is None:
            return 0
        return torch.sum(source_estimation == sources_num * torch.ones_like(source_estimation).float()).item()

    def get_regularized_loss(self, loss, l_eig=None):
        if l_eig is not None:
            loss_r = loss + self._eigenregularization_weight * l_eig
        else:
            loss_r = loss
        return torch.sum(loss_r)
