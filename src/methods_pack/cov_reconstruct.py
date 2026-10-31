from abc import ABC, abstractmethod
import logging
import os
from typing import Optional

import torch
import cvxpy as cp
import numpy as np

from src.utils import build_phi, psd_proj, toeplitz_proj, hermitian_proj, svt, device
from src.system_model import SystemModel

_logger = logging.getLogger(__name__)


class CovReconstructor(ABC):
    """
    Given observation tensor x from S sensors (B×S×T),
    returns batch of completed coarray covariances (B×U×U).
    """
    @abstractmethod
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        pass


class SampleCov(CovReconstructor):
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return sample_covariance(x).to(device=device)


class SpatialSmoothingReconstructor(CovReconstructor):
    """
    Calculates the covariance matrix using forward–backward spatial smoothing technique.
    """
    def __init__(self, sub_array_size=None):
        self.sub_array_size = sub_array_size

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure x has three dimensions (batch, sensors, samples)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        batch_size, sensor_number, samples_number = x.shape

        # Define subarray size and the number of overlapping subarrays
        if self.sub_array_size is None:
            self.sub_array_size = sensor_number // 2 + 1

        number_of_sub_arrays = sensor_number - self.sub_array_size + 1

        # Initialize the smoothed covariance matrix
        Rx_smoothed = torch.zeros(batch_size, self.sub_array_size, self.sub_array_size,
                                  dtype=torch.complex128, device=x.device)

        for j in range(number_of_sub_arrays):
            # Extract the j-th subarray
            x_sub = x[:, j:j + self.sub_array_size, :]

            # Forward covariance calculation
            cov_forward = torch.einsum("bmt, btl -> bml", x_sub,
                                       torch.conj(x_sub).transpose(1, 2)) / (samples_number - 1)

            # backward processing: take the complex conjugate before flipping
            x_sub_back = torch.flip(torch.conj(x_sub), dims=[1])
            cov_backward = torch.einsum("bmt, btl -> bml", x_sub_back,
                                        torch.conj(x_sub_back).transpose(1, 2)) / (samples_number - 1)

            # Average the forward and backward covariances for this subarray
            cov_fb = 0.5 * (cov_forward + cov_backward)

            # Aggregate over all subarrays
            Rx_smoothed += cov_fb / number_of_sub_arrays

        return Rx_smoothed


class AveragingReconstructor(CovReconstructor):
    """
    Calculates the virtual array covariance matrix, based on the paper: "Remarks on the Spatial Smoothing Step in
    Coarray MUSIC": every lag of the difference co-array is averaged over the sensor pairs that measure it and
    the averages are arranged as a Hermitian-Toeplitz virtual-ULA covariance ("direct augmentation"). Its signal
    subspace is the one spatial smoothing yields, so ESPRIT on it is the classical SS-ESPRIT baseline.

     Parameters
     ----------
      X (torch.Tensor): Input samples matrix.
      system_model (SystemModel): settings of the system model

    Returns
    -------
    Rx (torch.Tensor): virtual array's covariance matrix

    ``from_covariance`` exposes the same lag averaging for a covariance that was
    not computed from snapshots -- e.g. the surrogate covariance a trained
    SubspaceNet emits -- so a learned calibration can be followed by the
    classical completion (the ``probe`` method kind of the experiment runner).
    """
    def __init__(self, sys_model: SystemModel):
        self.L = len(sys_model.virtual_array_ula_seg)
        self.virtual_array = sys_model.virtual_array_ula_seg
        self.diff_array = sys_model.array[:, None] - sys_model.array[None, :]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.from_covariance(sample_covariance(x))

    def from_covariance(self, R: torch.Tensor) -> torch.Tensor:
        """(B,N,N) physical-array covariance -> (B,L,L) virtual-ULA covariance."""
        if R.dim() == 2:
            R = R.unsqueeze(0)
        B = R.shape[0]
        Rx = torch.zeros(B, self.L, self.L, dtype=torch.complex128, device=R.device)
        x_s_diff = torch.zeros(B, 2 * self.L - 1, dtype=torch.complex128, device=R.device)
        max_sensor = np.max(self.virtual_array)
        diff_array = torch.from_numpy(self.diff_array).to(R.device)

        for i, lag in enumerate(range(-max_sensor, max_sensor + 1)):
            pairs = diff_array == lag
            if pairs.any():
                x_s_diff[:, i] = torch.mean(R[:, pairs], dim=1)

        for j in range(self.L):
            start_idx = self.L - 1 - j
            Rx[:, :, j] = x_s_diff[:, start_idx:start_idx + self.L]

        return Rx.to(device=device)


class ADMMReconstructor(CovReconstructor):
    """
    Batched ADMM solver for the nuclear-norm covariance completion

    min ‖ΦRΦᴴ − Rₓₓ‖_F² + μ‖R‖_*
    s.t.  R  Hermitian–Toeplitz – PSD.

    ADMM implementation to the method proposed at:
    'Structured Nyquist Correlation Reconstruction for DOA Estimation With Sparse Arrays, 2023'
    """
    def __init__(self, sys_model: SystemModel, mu: float = 2.5e-3,
                     rho: float = 2, max_iter=400, tol_primal: float = 1e-7,
                     tol_dual: float = 1e-7,
                     verbose: bool = False):
        self.sys = sys_model
        self.phi = build_phi(self.sys.array)  # (|S|,|U|)
        self.phi_H = self.phi.t()
        self.U = self.phi.shape[1]  # |U|

        # mask diagonal  (P = Φᴴ Φ) → 1-D of length |U|²
        m = (self.phi_H @ self.phi).diag()  # (|U|,)
        self.P = (m[:, None] * m[None, :]).flatten()  # (|U|²,)

        self.mu = mu
        self.rho = rho
        self.max_iter = max_iter
        self.tol_primal = tol_primal
        self.tol_dual = tol_dual
        self._verbose = verbose

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns
        -------
        R_tilde : (B,|U|,|U|) complex tensor
        """
        Rx = sample_covariance(x)
        B, S, _ = Rx.shape
        U = self.U
        dev, dtype = Rx.device, Rx.dtype

        phi = self.phi.to(dev, dtype)
        phi_H = self.phi_H.to(dev, dtype)

        # ------------------------------------------------------------
        # measured part  Φᴴ Rₓₓ Φ  →  (B,|U|,|U|)
        # ------------------------------------------------------------
        meas = phi_H @ Rx @ phi
        vec_meas = meas.reshape(B, -1)  # (B, |U|²)

        # ------------------------------------------------------------
        # diagonal coefficients  (mask + 2ρI)⁻¹  (1-D then broadcast)
        # ------------------------------------------------------------
        inv_coeff = 1.0 / (self.P.to(dev, dtype) + 2 * self.rho)
        inv_coeff = inv_coeff.expand(B, -1)  # (B, |U|²)

        # ------------------------------------------------------------
        # initial variables  (B,|U|,|U|)
        # ------------------------------------------------------------
        R = hermitian_proj(meas)
        S = R.clone()
        T = toeplitz_proj(R)
        Udual = torch.zeros_like(R)
        Vdual = torch.zeros_like(R)

        S_prev, T_prev = S.clone(), T.clone()

        # ------------------------------------------------------------
        # ADMM iterations
        # ------------------------------------------------------------

        for k in range(self.max_iter):
            # R-update  (diagonal solve, batched)
            rhs = vec_meas + self.rho * (S - Udual + T - Vdual).reshape(B, -1)
            vec_R = inv_coeff * rhs
            R = vec_R.view(B, U, U)

            # S-update  (SVT)
            Z = R + Udual
            S = svt(Z, self.mu / self.rho)

            # T-update  (Herm-Toeplitz-PSD)
            W = R + Vdual
            T = psd_proj(toeplitz_proj(hermitian_proj(W)))

            # dual ascent
            Udual += R - S
            Vdual += R - T

            # convergence criteria (batch max)
            r_norm = torch.max(
                (R - S).flatten(1).norm(dim=1),
                (R - T).flatten(1).norm(dim=1)
            ).max()  # global primal residual

            s_norm = self.rho * torch.max(
                (S - S_prev).flatten(1).norm(dim=1),
                (T - T_prev).flatten(1).norm(dim=1)
            ).max()  # global dual residual

            if self._verbose and (k % 25 == 0):
                print(f"iter {k:4d} | primal {r_norm:.3e} | dual {s_norm:.3e}")

            if r_norm < self.tol_primal and s_norm < self.tol_dual:
                break

            S_prev.copy_(S)
            T_prev.copy_(T)

        return T


class ADMMReconstructorCVXPY(CovReconstructor):
    """
    Solver for the nuclear-norm covariance completion using CVXPY package

    min ‖ΦRΦᴴ − Rₓₓ‖_F² + μ‖R‖_*
    s.t.  R  Hermitian–Toeplitz – PSD.

    ADMM implementation to the method proposed at:
    'Structured Nyquist Correlation Reconstruction for DOA Estimation With Sparse Arrays, 2023'
    """
    def __init__(self, sys_model: SystemModel, mu: float = 2.5e-3, **unused_kwargs):
        self.sys = sys_model
        self.phi = build_phi(self.sys.array)  # (|S|,|U|)
        self.phi_H = self.phi.t()
        self.U = self.phi.shape[1]  # |U|
        self.S = self.phi.shape[0]  # |S|

        self.mu = mu
        self._solver = "SCS"   # Splitting Conic Solver, It solves primal-dual problems

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x: observations Tensor
        mu : float
            nuclear-norm weight μ in (17)
        solver : str
            CVXPY solver name (“SCS”, “MOSEK”, "CVXOPT", ...)

        Returns
        -------
        R_tilde : torch.Tensor (|U|, |U|)
            Toeplitz-PSD covariance fitted by nuclear-norm minimisation
        """
        R_xx = sample_covariance(x).cpu().numpy()  # (|S|,|S|)

        # CVXPY variable (complex Hermitian)
        R = cp.Variable((self.U, self.U), hermitian=True)

        # Toeplitz constraint: equality of diagonals
        toeplitz_constraints = []
        for k in range(-self.U + 1, self.U):
            diag = cp.diag(R, k)
            toeplitz_constraints.append(diag == cp.mean(diag))

        # PSD constraint
        constraints = toeplitz_constraints + [R >> 0]

        # Objective
        fit = cp.norm(self.phi @ R @ self.phi_H - R_xx, p='fro')
        obj = cp.Minimize(fit + self.mu * cp.normNuc(R))

        prob = cp.Problem(obj, constraints)
        prob.solve(solver=self._solver, verbose=False)

        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"CVXPY failed: {prob.status}")

        return torch.tensor(R.value, dtype=torch.complex64, device=x.device).unsqueeze(0)


class SPAReconstructor(CovReconstructor):
    """
    SPA -- Sparse and Parametric Approach (Yang, Xie, Zhang, IEEE TSP 2014):
    gridless, user-parameter-free covariance fitting solved as an SDP.

        min  tr(X) + tr(R̂⁻¹ Φ T Φᵀ)   s.t. [[X, R̂^½], [R̂^½, Φ T Φᵀ]] ⪰ 0,  T ⪰ 0
        (T ≥ N snapshots; the singular-R̂ variant is selected automatically)

    with T a |U|×|U| Hermitian PSD Toeplitz matrix over the full 0..max(array)
    grid (same Φ convention as ``ADMMReconstructor``), followed by the paper's
    post-processing T ← T − λ_min(T)·I. The output is consumed by ESPRIT
    exactly like the SNCR/ADMM output, so ``SPA_esprit`` and ``SNCR_esprit``
    differ only in the reconstruction step. This is the equal-noise-variance
    variant ("SPA+") used as the SPA baseline in the Subspace Representation
    Learning paper (their MATLAB ``SDP/SPA.m``).

    One interior-point SDP per sample (~0.5 s for MRA-7, ~1.4 s for MRA-8), so
    the batch is solved by a pool of worker processes (joblib/loky). The pool
    size defaults to the CPUs actually available to this process (cgroup/affinity
    aware, e.g. the few CPUs a scheduler assigns to a GPU job), never the node's
    core count. Override with ``n_jobs=`` or the ``SPA_N_JOBS`` environment variable.
    Solver failures never raise: the primary solver is retried with the fallback
    solver and, as a last resort, a co-array-averaged Toeplitz matrix is used
    and counted (see ``summary()``).

    Notes
    -----
    * ``get_cov_reconstruction_method`` remaps every method to ``sample`` for
      ULA arrays and wraps virtual-array reconstructors with spatial smoothing
      for coherent signals; both apply to SPA unchanged.
    * Only ESPRIT is a valid subspace method on the (virtual) output; MUSIC's
      search grid is built on the physical array (enforced at config load).
    """
    _MAX_JOBS = 32

    def __init__(self, sys_model: SystemModel, solver: str = "CLARABEL",
                 fallback_solver: Optional[str] = "SCS", noise: str = "none",
                 n_jobs: Optional[int] = None, backend: str = "processes",
                 chunk_size: Optional[int] = None, solver_opts: Optional[dict] = None,
                 rel_eig_floor: float = 1e-8, normalize: bool = True,
                 verbose: bool = False, **unused_kwargs):
        from src.methods_pack import spa_solver

        self.sys = sys_model
        self._solver_mod = spa_solver
        self.n_jobs = self._resolve_n_jobs(n_jobs)
        self.backend = "threads" if str(backend).lower().startswith("thread") else "processes"
        # chunk_size=None -> auto: ~2 chunks per worker per batch (all workers busy, balanced)
        self.chunk_size = None if chunk_size is None else max(1, int(chunk_size))

        opts = dict(solver_opts or {})
        if str(solver).upper() == "CLARABEL" and self.n_jobs > 1:
            # One solver thread per worker: the workers already fill the allocated
            # cores, and Clarabel's own thread pool would oversubscribe them.
            opts.setdefault("max_threads", 1)

        array = tuple(int(round(float(a))) for a in np.asarray(sys_model.array).ravel())
        self.spec = spa_solver.SPASpec(
            array=array,
            noise=str(noise).lower(),
            solver=str(solver).upper(),
            fallback_solver=(str(fallback_solver).upper() if fallback_solver else None),
            solver_opts=tuple(sorted(opts.items())),
            rel_eig_floor=float(rel_eig_floor),
            normalize=bool(normalize),
        )
        self.U = self.spec.aperture
        self.S = self.spec.n_sensors
        seg = getattr(sys_model, "virtual_array_ula_seg", None)
        if seg is not None and len(seg) != self.U:
            _logger.warning("SPA: array %s has co-array holes (hole-free segment %d < aperture %d); "
                            "unobserved lags are constrained only by PSD-Toeplitz structure",
                            array, len(seg), self.U)
        self._verbose = verbose
        self._pool_failed = False

        self.n_total = 0
        self.n_inaccurate = 0
        self.n_failed = 0
        if unused_kwargs:
            _logger.debug("SPA: ignoring unknown kwargs %s", sorted(unused_kwargs))
        _logger.info("SPA reconstructor: array=%s (U=%d), solver=%s (fallback=%s), noise=%s, "
                     "%d worker %s", array, self.U, self.spec.solver, self.spec.fallback_solver,
                     self.spec.noise, self.n_jobs, self.backend)

    @classmethod
    def _resolve_n_jobs(cls, n_jobs: Optional[int]) -> int:
        """kwarg > SPA_N_JOBS env > physical cores available to this process.

        ``joblib.cpu_count`` honours the cgroup / CPU affinity of the process
        (so a job limited to a few CPUs never sees the node's full core count),
        and ``only_physical_cores`` skips hyperthreads, which do not speed up
        an interior-point solve (measured: 8 workers on 4P+8E laptop cores were
        slower than 4).
        """
        if n_jobs is None:
            env = os.environ.get("SPA_N_JOBS")
            if env:
                n_jobs = int(env)
        if n_jobs is None or int(n_jobs) <= 0:
            try:
                import joblib
                n_jobs = joblib.cpu_count(only_physical_cores=True)
            except Exception:  # pragma: no cover - joblib missing
                n_jobs = 1
        return int(max(1, min(int(n_jobs), cls._MAX_JOBS)))

    def _solve_batch(self, R_np: np.ndarray, n_snapshots: int):
        B = R_np.shape[0]
        chunk = self.chunk_size or max(1, -(-B // (2 * self.n_jobs)))  # ceil(B / (2 n_jobs))
        chunks = [R_np[i:i + chunk] for i in range(0, B, chunk)]
        results = None
        if self.n_jobs > 1 and len(chunks) > 1 and not self._pool_failed:
            try:
                from joblib import Parallel, delayed
                results = Parallel(n_jobs=min(self.n_jobs, len(chunks)), prefer=self.backend,
                                   max_nbytes=None)(
                    delayed(self._solver_mod.solve_chunk)(self.spec, c, n_snapshots) for c in chunks)
            except Exception as exc:  # worker spawn / import failure -> sequential
                _logger.warning("SPA: parallel pool failed (%s: %s); solving sequentially",
                                type(exc).__name__, exc)
                self._pool_failed = True
                results = None
        if results is None:
            results = [self._solver_mod.solve_chunk(self.spec, c, n_snapshots) for c in chunks]
        T_np = np.concatenate([r[0] for r in results], axis=0)
        statuses = [s for r in results for s in r[1]]
        return T_np, statuses

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns
        -------
        R_tilde : (B,|U|,|U|) complex128 tensor on ``x.device``
        """
        Rx = sample_covariance(x)
        n_snapshots = int(x.shape[-1])
        R_np = Rx.detach().cpu().numpy().astype(np.complex128)

        T_np, statuses = self._solve_batch(R_np, n_snapshots)

        n_fallback = sum(s == self._solver_mod.FALLBACK_STATUS for s in statuses)
        n_inacc = sum(s == "optimal_inaccurate" for s in statuses)
        self.n_total += len(statuses)
        self.n_failed += n_fallback
        self.n_inaccurate += n_inacc
        if n_fallback:
            _logger.warning("SPA: %d/%d samples in this batch fell back to co-array averaging "
                            "(all solvers failed)", n_fallback, len(statuses))
        elif self._verbose:
            _logger.info("SPA: batch of %d solved (%d inaccurate)", len(statuses), n_inacc)

        T = torch.from_numpy(T_np).to(device=x.device, dtype=torch.complex128)
        return toeplitz_proj(hermitian_proj(T))

    def summary(self) -> str:
        return (f"SPA solved {self.n_total} samples: {self.n_inaccurate} optimal_inaccurate, "
                f"{self.n_failed} fallback(s) ({self.n_jobs} worker {self.backend})")

    def __str__(self):
        return "spa"


class SpatialSmoothingAfterReconstruction(CovReconstructor):
    """
    Wrapper reconstructor:
      1) Reconstruct virtual covariance using any base reconstructor.
      2) Apply (forward or forward-backward) spatial smoothing on the reconstructed covariance.

    Notes / assumptions:
    - Assumes the reconstructed covariance is ordered as a *contiguous ULA* virtual array (indices 0..U-1).
      This matches Toeplitz/ULA-segment covariance completion methods (Averaging, ADMM, etc.).
    """

    def __init__(
        self,
        base_reconstructor: CovReconstructor,
        sub_array_size: Optional[int] = None,
        forward_backward: bool = True,
    ):
        self.base = base_reconstructor
        self.sub_array_size = sub_array_size
        self.forward_backward = forward_backward

    @staticmethod
    def _smooth_covariance(
        R: torch.Tensor,
        sub_array_size: Optional[int] = None,
        forward_backward: bool = True,
    ) -> torch.Tensor:
        """
        Spatial smoothing in the covariance domain:
            R_ss = (1/K) * sum_{j=0}^{K-1} R[j:j+L, j:j+L]
        and optional forward-backward:
            R_fb = 0.5 * (R_sub + J * conj(R_sub) * J)
        where J is the exchange (reversal) matrix.

        Parameters
        ----------
        R : (B,U,U) or (U,U) complex tensor

        Returns
        -------
        R_ss : (B,L,L)
        """
        if R.dim() == 2:
            R = R.unsqueeze(0)

        B, U, _ = R.shape
        dev, dtype = R.device, R.dtype

        L = sub_array_size
        if L is None:
            L = U // 2 + 1
        L = int(L)

        if L < 1 or L > U:
            raise ValueError(f"Invalid sub_array_size={L}. Must satisfy 1 <= L <= U={U}.")

        K = U - L + 1  # number of overlapping subarrays

        R_ss = torch.zeros((B, L, L), dtype=dtype, device=dev)

        # Exchange (reversal) matrix for forward-backward smoothing
        if forward_backward:
            J = torch.flip(torch.eye(L, dtype=dtype, device=dev), dims=[1])  # (L,L)

        for j in range(K):
            R_sub = R[:, j:j + L, j:j + L]  # (B,L,L)

            if forward_backward:
                # Π R* Π, covariance-domain backward term
                R_back = J @ R_sub.conj() @ J
                R_sub = 0.5 * (R_sub + R_back)

            R_ss += R_sub

        R_ss /= K
        return R_ss

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        R_virtual = self.base(x)  # expected (B,U,U) or (U,U)
        return self._smooth_covariance(
            R_virtual,
            sub_array_size=self.sub_array_size,
            forward_backward=self.forward_backward,
        )



def sample_covariance(x: torch.Tensor):
    """
    Calculates the sample covariance matrix.

    Args:
    -----
        X (torch.Tensor): Input samples matrix.

    Returns:
    --------
        Rx (torch.Tensor): Covariance matrix.
    """
    if x.dim() == 2:
        x = x[None, :, :]
    batch_size, sensor_number, samples_number = x.shape
    Rx = torch.einsum("bmt, btl -> bml", x, torch.conj(x).transpose(1, 2)) / samples_number
    return Rx


def get_cov_reconstruction_method(method: str, sys_model: SystemModel, **kwargs):
    method = method.lower()
    if not sys_model.is_sparse_array:
        method = "sample"

    # --- pop spatial smoothing kwargs so they won't leak into ADMM/CVXPY ---
    ss_sub_array_size = kwargs.pop("sub_array_size", None)
    ss_forward_backward = kwargs.pop("forward_backward", True)

    # --- build the base reconstructor ---
    if method == 'sample':
        if sys_model.params.signal_nature == 'coherent':
            # This is your existing "from observations" smoothing (physical array).
            recon = SpatialSmoothingReconstructor(sub_array_size=ss_sub_array_size)
        else:
            recon = SampleCov()

    elif method == 'averaging':
        recon = AveragingReconstructor(sys_model)

    elif method == 'admm':
        recon = ADMMReconstructor(sys_model, **kwargs)

    elif method == 'admm_cvxpy':
        recon = ADMMReconstructorCVXPY(sys_model, **kwargs)

    elif method == 'spa':
        recon = SPAReconstructor(sys_model, **kwargs)

    else:
        raise ValueError(f"The covariance Reconstruction method: {method} isn't supported")

    # --- if coherent + sparse + NOT sample: smooth AFTER reconstructing the virtual covariance ---
    if sys_model.is_sparse_array and sys_model.params.signal_nature == 'coherent' and method != 'sample':
        recon = SpatialSmoothingAfterReconstruction(
            base_reconstructor=recon,
            sub_array_size=ss_sub_array_size,
            forward_backward=ss_forward_backward,
        )

    return recon

