"""Shared helpers: device selection, seeding, projections and small layers.

Based on Subspace-Net (D. H. Shmuel, 2021).

* device / resolve_seed / set_unified_seed: compute device and process seeding.
* gram_diagonal_overload, diag_loading: Hermitian PSD conditioning of covariances.
* build_phi, hermitian_proj, toeplitz_proj, psd_proj, svt: the co-array selection matrix
  and the projections / proximal steps used by the ADMM reconstruction.
* resolve_param, validate_constant_sources_number: config and batch helpers.
* LearnableSkipConnection, L2NormLayer, AntiRectifier, SpectralNormalization,
  MultipleInputIdentity: building blocks of the SubspaceNet models.
"""

# Imports
import os
import logging
from typing import Optional, Union, Tuple
from torch import Tensor
import numpy as np
import torch

import random
import secrets
import torch.nn as nn

# Constants
R2D = 180 / np.pi
D2R = 1 / R2D
def _resolve_device():
    """Pick the compute device.

    Honors the ``DUNES_DEVICE`` environment variable (set by the entry point's
    ``--device`` flag) so jobs can be forced onto CPU/CUDA without editing code.
    Falls back to auto-detection (cuda:0 if available, else cpu).
    """
    requested = os.environ.get("DUNES_DEVICE", "auto").strip().lower()
    if requested in ("", "auto"):
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if requested == "cuda":
        return torch.device("cuda:0")
    return torch.device(requested)


device = _resolve_device()
logging.getLogger(__name__).info("Running on device: %s", device)


# Functions




def resolve_seed(seed: Optional[int] = None) -> int:
    """The process seed to run with: ``seed`` when given, else a fresh random one.

    Callers log the returned value; it is also recorded in every experiment cell
    and run directory, so a randomly seeded run can still be repeated exactly.
    """
    if seed is not None:
        return int(seed)
    # Leaves headroom for seed + round under numpy's 2**32 limit.
    return secrets.randbelow(2 ** 31)


def set_unified_seed(seed: int):
    """
    Sets the seed value for random number generators in Python libraries.

    Args:
        seed (int): The seed value to set for the random number generators.

    Returns:
        None

    Raises:
        None

    Examples:
        >>> set_unified_seed(resolve_seed(None))

    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.use_deterministic_algorithms(False)
    else:
        torch.use_deterministic_algorithms(True)






def gram_diagonal_overload(Kx: torch.Tensor, eps: float):
    """Multiply a matrix Kx with its Hermitian conjecture (gram matrix),
        and adds eps to the diagonal values of the matrix,
        ensuring a Hermitian and PSD (Positive Semi-Definite) matrix.

    Args:
    -----
        Kx (torch.Tensor): Complex matrix with shape [BS, N, N],
            where BS is the batch size and N is the matrix size.
        eps (float): Constant multiplier added to each diagonal element.

    Returns:
    --------
        torch.Tensor: Hermitian and PSD matrix with shape [BS, N, N].

    """
    # Insuring Tensor input
    if not isinstance(Kx, torch.Tensor):
        Kx = torch.tensor(Kx)
    Kx = Kx.to(device)
    B, N, _ = Kx.shape
    Kx_garm = torch.bmm(Kx.conj().transpose(1, 2), Kx)

    tr = torch.real(torch.diagonal(Kx_garm, dim1=-2, dim2=-1)).sum(-1)  # (B,)
    eps = (eps * (tr / N)).view(B, 1, 1)  # scale-aware loading

    eps_addition = (eps * torch.diag(torch.ones(Kx_garm.shape[-1], device=device))).to(device)
    Kx_Out = Kx_garm + eps_addition
    # Kx_Out = 0.5 * (Kx_Out + Kx_Out.conj().transpose(-1, -2))

    # # check if the matrix is Hermitian - A^H = A
    # mask = (torch.abs(Kx_Out - Kx_Out.conj().transpose(1, 2)) > 1e-6)
    # if mask.any():
    #     batch_mask = mask.any(dim=(1, 2))
    #     warnings.warn(
    #         f"gram_diagonal_overload: {batch_mask.sum()} matrices in the batch aren't hermitian, taking the average of R and R^H.")
    #     Kx_Out[batch_mask] = 0.5 * (Kx_Out[batch_mask] + Kx_Out[batch_mask].conj().transpose(1, 2))

    return Kx_Out


Number = Union[int, float]


def resolve_param(value: Union[Number, Tuple[Number, Number]], rng=None) -> Number:
    """Resolve a scalar-or-range parameter to a concrete value.

    When ``rng`` (an ``np.random.Generator``) is given, draws are reproducible
    and come from that generator instead of the global Python ``random`` module.
    Note the inclusive/exclusive difference: ``random.randint(low, high)`` is
    inclusive of ``high`` whereas ``Generator.integers`` is exclusive, so we use
    ``endpoint=True`` to preserve the original inclusive semantics.
    """
    if isinstance(value, (tuple, list)):
        low, high = value
        if isinstance(low, int) and isinstance(high, int):
            if rng is not None:
                return int(rng.integers(low, high, endpoint=True))
            return random.randint(low, high)
        else:
            if rng is not None:
                return float(rng.uniform(low, high))
            return random.uniform(low, high)
    return value


def validate_constant_sources_number(sources_num):
    if (sources_num != sources_num[0]).any():
        # in this case, the sources number is not the same for all samples in the batch
        raise Exception(f"train_model:"
                        f" The sources number is not the same for all samples in the batch.")


class SpectralNormalization(nn.Module):
    """
    Scale each matrix K in a batch by its largest singular value.

    Parameters
    ----------
    eps : float, optional (default=1e-12)
        Positive constant added to the denominator to avoid division by zero.
        It is saved as a buffer so it moves with the module across devices.
    """

    def __init__(self, eps: float = 1e-12):
        super().__init__()
        # saved+loaded, moved with .to(), no grad, not in parameters()
        self.register_buffer("eps", torch.tensor(float(eps)))

    def forward(self, K: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        K : torch.Tensor
            Input batch, shape (B, M, N), ``float`` or ``complex`` dtype.

        Returns
        -------
        torch.Tensor
            Normalised batch, same shape, dtype, and device as K.
        """
        if K.ndim != 3:
            raise ValueError(
                f"SpectralNormalizeK expects (B,M,N) input, got {K.shape}"
            )

        sigma_max = torch.linalg.norm(K, ord=2, dim=(-2, -1))  # (B,)
        sigma_max = sigma_max.clamp_min(self.eps)  # avoid div‑0 when K ≈ 0
        K_hat = K / sigma_max[..., None, None]
        return K_hat


# ─────────────────── helper: build Φ (|S|×|U|) ──────────────────
def build_phi(array) -> Tensor:
    max_element = array.max()
    s = torch.as_tensor(array, dtype=torch.int64, device=device)
    v = torch.arange(max_element + 1, dtype=torch.int64, device=device)   # The presumed ULA
    phi = torch.zeros(s.numel(), v.numel(), device=device)
    for i, p in enumerate(s):
        phi[i, (v == p).nonzero(as_tuple=True)[0]] = 1.0
    return phi


# ───────────── projections & prox  ─────────────

def hermitian_proj(X: Tensor) -> Tensor:
    return 0.5 * (X + X.conj().transpose(-2, -1))


def toeplitz_proj(H: Tensor) -> Tensor:
    B, L, _ = H.shape
    T = H.clone()
    for d in range(-L + 1, L):
        diag = H.diagonal(d, dim1=-2, dim2=-1)  # (B, L-|d|)
        mean = diag.mean(dim=-1, keepdim=True)
        T.diagonal(d, dim1=-2, dim2=-1).copy_(mean.expand_as(diag))
    return T


def psd_proj(T: Tensor) -> Tensor:
    lam, U = torch.linalg.eigh(T)
    phase = U[..., 0, :].angle()
    U = U * torch.exp(-1j * phase)[..., None, :]
    lam_clipped = torch.clamp(lam, min=0.0)
    return (U * lam_clipped.unsqueeze(-2)) @ U.transpose(-2, -1).conj()


def svt(Z: Tensor, tau) -> Tensor:
    U, s, Vh = torch.linalg.svd(Z)
    s_shrink = torch.clamp(s - tau, min=0.0)
    return (U * s_shrink.unsqueeze(-2)) @ Vh

def diag_loading(mat: Tensor, training=False) -> Tensor:
    mat = hermitian_proj(mat)
    B, N, _ = mat.shape
    I = torch.eye(N, device=mat.device, dtype=mat.dtype).expand(B, N, N)

    eps = 1e-6   # loading
    sigma = 1e-6 if training else 0.0  # tiny training-only dither
    E = hermitian_proj(torch.randn_like(mat))
    return mat + eps*I + sigma*E


class LearnableSkipConnection(nn.Module):
    def __init__(self, alpha: float = 0.0):
        """Initializes the learnable skip connection.
        Args:
            alpha (float): Initial value for the learnable parameter.
        """
        super(LearnableSkipConnection, self).__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha), requires_grad=True)
        self.eps = 1e-8

    def forward(self, x1, x2):
        return x1 + torch.clamp(self.alpha, min=self.eps, max=1.0 - self.eps) * x2

    def __repr__(self):
        return f"LearnableSkipConnection(alpha={self.alpha.item()})"


class L2NormLayer(nn.Module):
    """
    L2 normalization layer - normalizes tensor to unit Frobenius norm.
    Can normalize over specified dimensions.
    """
    def __init__(self, dim=(1, 2), eps=1e-8):
        super(L2NormLayer, self).__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        return torch.nn.functional.normalize(x, p=2, dim=self.dim, eps=self.eps)

    def __repr__(self):
        return f"L2NormLayer(dim={self.dim}, eps={self.eps})"


class AntiRectifier(nn.Module):
    """
    Anti-rectifier activation that doubles channels by concatenating
    ReLU(x) and ReLU(-x).
    """
    def __init__(self, relu_inplace=False):
        super(AntiRectifier, self).__init__()
        self.relu = nn.ReLU(inplace=relu_inplace)

    def forward(self, x):
        return torch.cat((self.relu(x), self.relu(-x)), dim=1)

    def __repr__(self):
        return "AntiRectifier()"


class MultipleInputIdentity(nn.Module):
    """Identity module that accepts multiple inputs but returns only the first."""
    def __init__(self):
        super(MultipleInputIdentity, self).__init__()

    def forward(self, *inputs):
        return inputs[0]

    def __repr__(self):
        return "MultipleInputIdentity()"
