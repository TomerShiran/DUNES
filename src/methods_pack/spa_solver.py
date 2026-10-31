"""SPA: Sparse and Parametric Approach (gridless covariance fitting) -- solver core.

Implements the covariance-fitting SDP of

    Z. Yang, L. Xie, C. Zhang, "A Discretization-Free Sparse and Parametric
    Approach for Linear Array Signal Processing", IEEE TSP 62(19), 2014.

for a sparse linear array (SLA) with sensor index set ``array`` (aperture
``U = max(array) + 1``).  The virtual-ULA covariance is a U x U Hermitian PSD
Toeplitz matrix ``T`` and the physical covariance is ``Phi T Phi^T`` where
``Phi`` is the row-selection matrix (same convention as ``src.utils.build_phi``).

Equal-noise-variance variant ("SPA+", noise absorbed into ``T``; identical to
the reference MATLAB implementation ``SDP/SPA.m`` of the Subspace
Representation Learning repo):

    T >= N snapshots (paper eq. 32):
        min  tr(X) + tr( R^-1 Phi T Phi^T )
        s.t. [[X, R^1/2], [R^1/2, Phi T Phi^T]] >= 0,  T >= 0
    T <  N snapshots (paper eq. 33, singular sample covariance):
        min  tr(X) + tr( Phi T Phi^T )
        s.t. [[X, R], [R, Phi T Phi^T]] >= 0,  T >= 0

Post-processing (paper Sec. III-D): ``T <- T - lambda_min(T) I`` so the signal
part is rank deficient; the result is handed to a subspace method (ESPRIT).

This module is deliberately torch-free: it is imported by joblib/loky worker
processes, which must stay light and must never inherit a CUDA context.
The compiled cvxpy problems are cached per process (a compiled ``cp.Problem``
is not picklable) and re-solved with new parameter values (DPP), so the
canonicalisation cost is paid once per worker.
"""
from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import cvxpy as cp
import numpy as np

logger = logging.getLogger(__name__)

ACCEPTED_STATUSES = ("optimal", "optimal_inaccurate")
FALLBACK_STATUS = "fallback"
NOISE_MODELS = ("none", "scalar", "diag")


class SPASpec(NamedTuple):
    """Hashable description of one SPA problem family (used as cache key and
    as the picklable task argument sent to worker processes)."""
    array: Tuple[int, ...]                       # physical sensor indices (integers)
    noise: str = "none"                          # none | scalar | diag  (explicit noise term)
    solver: str = "CLARABEL"                     # primary cvxpy solver
    fallback_solver: Optional[str] = "SCS"       # tried when the primary fails / is not accepted
    solver_opts: Tuple[Tuple[str, Any], ...] = ()  # kwargs for the *primary* solver only
    rel_eig_floor: float = 1e-8                  # eigenvalue floor (relative to lambda_max) for R^-1, R^1/2
    normalize: bool = True                       # divide R by tr(R)/N before solving (tolerance hygiene)

    @property
    def n_sensors(self) -> int:
        return len(self.array)

    @property
    def aperture(self) -> int:
        return int(max(self.array)) + 1


class _Compiled(NamedTuple):
    prob: cp.Problem
    T: cp.Variable
    params: Dict[str, cp.Parameter]


_PROBLEMS: Dict[Tuple[SPASpec, str], _Compiled] = {}


def selection_matrix(array: Tuple[int, ...]) -> np.ndarray:
    """Phi (N x U) with Phi[i, array[i]] = 1 (same as ``src.utils.build_phi``)."""
    arr = np.asarray(array, dtype=int)
    U = int(arr.max()) + 1
    phi = np.zeros((arr.size, U))
    phi[np.arange(arr.size), arr] = 1.0
    return phi


def _hermitian(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.conj().T)


def _build_problem(spec: SPASpec, branch: str) -> _Compiled:
    if spec.noise not in NOISE_MODELS:
        raise ValueError(f"SPA: unknown noise model '{spec.noise}' (choose from {NOISE_MODELS})")
    N, U = spec.n_sensors, spec.aperture
    phi = selection_matrix(spec.array)

    T = cp.Variable((U, U), hermitian=True, name="T")
    X = cp.Variable((N, N), hermitian=True, name="X")

    # Hermitian Toeplitz: consecutive entries of every super-diagonal are equal
    # (the sub-diagonals follow from Hermitian symmetry).
    constraints = []
    for k in range(0, U - 1):
        d = cp.diag(T, k)
        constraints.append(d[1:] == d[:-1])

    Z = phi @ T @ phi.T
    if spec.noise == "scalar":
        sigma = cp.Variable(nonneg=True, name="sigma")
        Z = Z + sigma * np.eye(N)
    elif spec.noise == "diag":
        sigma = cp.Variable(N, nonneg=True, name="sigma")
        Z = Z + cp.diag(sigma)

    params: Dict[str, cp.Parameter] = {}
    if branch == "full_rank":
        params["Rinv"] = cp.Parameter((N, N), hermitian=True, name="Rinv")
        params["Rhalf"] = cp.Parameter((N, N), hermitian=True, name="Rhalf")
        objective = cp.real(cp.trace(X)) + cp.real(cp.trace(params["Rinv"] @ Z))
        constraints.append(cp.bmat([[X, params["Rhalf"]], [params["Rhalf"], Z]]) >> 0)
    elif branch == "rank_def":
        params["R"] = cp.Parameter((N, N), hermitian=True, name="R")
        objective = cp.real(cp.trace(X)) + cp.real(cp.trace(Z))
        constraints.append(cp.bmat([[X, params["R"]], [params["R"], Z]]) >> 0)
    else:
        raise ValueError(f"SPA: unknown branch '{branch}'")
    constraints.append(T >> 0)

    prob = cp.Problem(cp.Minimize(objective), constraints)
    if not prob.is_dcp(dpp=True):  # pragma: no cover - formulation invariant
        raise RuntimeError("SPA problem is not DPP; parameters would be re-canonicalised per solve")
    return _Compiled(prob=prob, T=T, params=params)


def _get_problem(spec: SPASpec, branch: str) -> _Compiled:
    key = (spec, branch)
    comp = _PROBLEMS.get(key)
    if comp is None:
        comp = _build_problem(spec, branch)
        _PROBLEMS[key] = comp
    return comp


def _prepare(R: np.ndarray, spec: SPASpec, n_snapshots: int):
    """Symmetrise / normalise R and pick the SDP branch.

    Returns (branch, parameter values, scale).
    """
    N = spec.n_sensors
    R = _hermitian(np.asarray(R, dtype=np.complex128))
    scale = 1.0
    if spec.normalize:
        scale = float(np.trace(R).real) / N
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
    Rn = R / scale
    w, V = np.linalg.eigh(Rn)
    w_max = max(float(w.max()), np.finfo(float).tiny)
    full_rank = (n_snapshots >= N) and (float(w.min()) > spec.rel_eig_floor * w_max)
    if full_rank:
        w_f = np.maximum(w, spec.rel_eig_floor * w_max)
        Rinv = (V * (1.0 / w_f)) @ V.conj().T
        Rhalf = (V * np.sqrt(w_f)) @ V.conj().T
        return "full_rank", {"Rinv": _hermitian(Rinv), "Rhalf": _hermitian(Rhalf)}, scale
    if float(w.min()) < 0.0:  # numerically indefinite sample covariance
        Rn = Rn + (1e-9 - float(w.min())) * np.eye(N)
    return "rank_def", {"R": _hermitian(Rn)}, scale


def remove_noise_floor(T: np.ndarray) -> np.ndarray:
    """Paper Sec. III-D post-processing: make the Toeplitz estimate rank deficient."""
    T = _hermitian(np.asarray(T, dtype=np.complex128))
    lam_min = float(np.linalg.eigvalsh(T)[0])
    return T - lam_min * np.eye(T.shape[0])


def coarray_toeplitz_fallback(R: np.ndarray, array: Tuple[int, ...]) -> np.ndarray:
    """Cheap deterministic stand-in used when every solver fails: lag-average the
    physical covariance over the difference co-array, embed as a U x U Hermitian
    Toeplitz matrix (unobserved lags -> 0) and shift it to be PSD."""
    arr = np.asarray(array, dtype=int)
    U = int(arr.max()) + 1
    R = _hermitian(np.asarray(R, dtype=np.complex128))
    diff = arr[:, None] - arr[None, :]
    u = np.zeros(U, dtype=np.complex128)
    for lag in range(U):
        mask = diff == lag
        if mask.any():
            u[lag] = R[mask].mean()
    idx = np.arange(U)
    lags = idx[:, None] - idx[None, :]
    T = np.where(lags >= 0, u[np.abs(lags)], np.conj(u[np.abs(lags)]))
    return remove_noise_floor(T)


def solve_one(spec: SPASpec, R: np.ndarray, n_snapshots: int) -> Tuple[np.ndarray, str]:
    """Solve SPA for one physical sample covariance ``R`` (N x N).

    Returns ``(T, status)`` with ``T`` the (U x U) noise-floor-removed Hermitian
    Toeplitz estimate and ``status`` one of ``optimal``, ``optimal_inaccurate``
    or ``fallback``.  Never raises on solver failure.
    """
    branch, values, scale = _prepare(R, spec, n_snapshots)
    candidates = [spec.solver]
    if spec.fallback_solver and spec.fallback_solver != spec.solver:
        candidates.append(spec.fallback_solver)
    last_error: Optional[str] = None
    for solver in candidates:
        try:
            comp = _get_problem(spec, branch)
            for name, value in values.items():
                comp.params[name].value = value
            opts = dict(spec.solver_opts) if solver == spec.solver else {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # cvxpy's "Solution may be inaccurate" spam
                comp.prob.solve(solver=solver, **opts)
            status = comp.prob.status
            T_val = comp.T.value
            if status in ACCEPTED_STATUSES and T_val is not None and np.all(np.isfinite(T_val)):
                return remove_noise_floor(T_val) * scale, status
            last_error = f"{solver}: status={status}"
        except Exception as exc:  # SolverError, numerical failures inside the solver, ...
            last_error = f"{solver}: {type(exc).__name__}: {exc}"
    logger.debug("SPA: all solvers failed (%s); using co-array Toeplitz fallback", last_error)
    return coarray_toeplitz_fallback(R, spec.array), FALLBACK_STATUS


def solve_chunk(spec: SPASpec, R_chunk: np.ndarray, n_snapshots: int) -> Tuple[np.ndarray, List[str]]:
    """Worker task: solve SPA for a stack of covariances ``R_chunk`` (b x N x N)."""
    R_chunk = np.asarray(R_chunk, dtype=np.complex128)
    if R_chunk.ndim == 2:
        R_chunk = R_chunk[None]
    outs, statuses = [], []
    for R in R_chunk:
        T, status = solve_one(spec, R, n_snapshots)
        outs.append(T)
        statuses.append(status)
    return np.stack(outs, axis=0), statuses
