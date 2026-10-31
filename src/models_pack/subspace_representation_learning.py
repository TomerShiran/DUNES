"""
Subspace Representation Learning (SRL) benchmark.

Implements the WRN-16-8 backbone that maps physical-array snapshots to an M×M
virtual-ULA Gram matrix G = X X^H, trained with a geodesic subspace loss.
Either MUSIC or ESPRIT can be used downstream for DoA extraction.

Reference:
    K.-L. Chen, B. D. Rao — "Subspace Representation Learning for Sparse Linear
    Arrays to Localize More Sources than Sensors" (arXiv 2408.16605).
"""

import torch
import torch.nn as nn

from src.models_pack.parent_model import ParentModel
from src.system_model import SystemModel
from src.methods_pack.music import MUSIC
from src.methods_pack.esprit import ESPRIT
from src.metrics.criterions import set_criterions


# ---------------------------------------------------------------------------
# WRN building blocks
# ---------------------------------------------------------------------------

class PreActBasicBlock(nn.Module):
    """Pre-activation BasicBlock for WRN (no BatchNorm, bias=True, Kaiming init).

    Pre-activation order:
        ReLU → Conv3×3 → ReLU → Conv3×3 + shortcut (1×1 conv when needed).
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.relu = nn.ReLU(inplace=False)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride,
                               padding=1, bias=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1,
                               padding=1, bias=True)

        # Projection shortcut when shape changes
        self.shortcut = None
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1,
                                      stride=stride, bias=True)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                        nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.relu(x)
        shortcut = self.shortcut(y) if self.shortcut is not None else x
        y = self.conv1(y)
        y = self.relu(y)
        y = self.conv2(y)
        return y + shortcut


class WRN16_8CovNet(nn.Module):
    """Wide Residual Network backbone (WRN-16-8, pre-activation, no BN).

    Input : [B, 2, N, N]  real float32
    Output: [B, M, M]     complex64, Hermitian PSD (= X X^H)
    """

    def __init__(self, N: int, M: int,
                 widths: tuple = (128, 256, 512),
                 blocks: tuple = (2, 2, 2)):
        super().__init__()
        self.M = M
        w1, w2, w3 = widths

        # Expansion convolution
        self.expand = nn.Conv2d(2, w1, kernel_size=3, stride=1, padding=1, bias=True)

        # Stage 1: stride=1 throughout
        self.stage1 = self._make_stage(w1, w1, blocks[0], stride=1)
        # Stage 2: first block downsamples
        self.stage2 = self._make_stage(w1, w2, blocks[1], stride=2)
        # Stage 3: first block downsamples
        self.stage3 = self._make_stage(w2, w3, blocks[2], stride=2)

        self.relu = nn.ReLU(inplace=False)
        self.pool = nn.AdaptiveAvgPool2d(output_size=1)

        # Flatten + linear to 2*M*M real scalars
        self.fc = nn.Linear(w3, 2 * M * M, bias=True)

        self._init_expand_and_fc()

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = [PreActBasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(PreActBasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def _init_expand_and_fc(self):
        nn.init.kaiming_normal_(self.expand.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(self.expand.bias)
        nn.init.kaiming_normal_(self.fc.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 2, N, N] real
        y = self.expand(x)               # [B, w1, N, N]
        y = self.stage1(y)               # [B, w1, N, N]
        y = self.stage2(y)               # [B, w2, N/2, N/2]
        y = self.stage3(y)               # [B, w3, N/4, N/4]
        y = self.relu(y)
        y = self.pool(y)                 # [B, w3, 1, 1]
        y = y.flatten(1)                 # [B, w3]
        y = self.fc(y)                   # [B, 2*M*M]

        # Reshape to complex [B, M, M]
        y = y.view(-1, 2, self.M, self.M)
        X = y[:, 0, :, :] + 1j * y[:, 1, :, :]   # [B, M, M] complex64
        # Gram product → Hermitian PSD
        G = X @ X.conj().transpose(-1, -2)         # [B, M, M] complex64
        return G


# ---------------------------------------------------------------------------
# Main SRL model
# ---------------------------------------------------------------------------

class SubspaceRepresentationLearning(ParentModel):
    """Subspace Representation Learning (SRL) model.

    Wraps WRN16_8CovNet backbone with:
    - geodesic subspace loss for training,
    - configurable downstream subspace method (MUSIC / ESPRIT) for DoA.

    Parameters
    ----------
    system_model : SystemModel
    criterion : str
        Training loss tag. Use "subspace_geodesic" (loss is built-in; tag is cosmetic).
    subspace_method : str
        Downstream DoA estimator: "music" | "esprit".
    test_criterion : str
        Test-time DoA metric. Typically "rmspe".
    wrn_widths : tuple
        Channel widths for WRN stages. Paper default: (128, 256, 512).
    blocks_per_stage : tuple
        Blocks per WRN stage. Paper default: (2, 2, 2).
    """

    def __init__(
        self,
        system_model: SystemModel,
        criterion: str = "subspace_geodesic",
        subspace_method: str = "esprit",
        test_criterion: str = "rmspe",
        wrn_widths: tuple = (128, 256, 512),
        blocks_per_stage: tuple = (2, 2, 2),
    ):
        super().__init__(system_model)
        self.N = system_model.params.N

        self.M = int(round(float(system_model.array.max()))) + 1

        # Register virtual-ULA positions as a buffer for R₀ construction.
        pos = torch.arange(self.M, dtype=torch.float32)
        self.register_buffer("ula_positions", pos)   # [M]

        # WRN backbone: [B, 2, N, N] → [B, M, M] complex PSD
        self.backbone = WRN16_8CovNet(
            N=self.N, M=self.M,
            widths=tuple(wrn_widths),
            blocks=tuple(blocks_per_stage),
        )

        # Training loss tag (loss computed in geodesic_subspace_loss)
        self.training_loss_name = criterion

        # Downstream subspace method for DoA extraction (inference)
        self.subspace_method = self._build_subspace_method(subspace_method)
        self.test_subspace_method = self.subspace_method

        # Test-time DoA criterion
        self.test_criterion = set_criterions(test_criterion, system_model.array)[0]

    # ------------------------------------------------------------------
    # Subspace method factory
    # ------------------------------------------------------------------

    def _build_subspace_method(self, name: str) -> nn.Module:
        """Route a string name to the concrete subspace-method instance."""
        name = name.lower()
        if name.startswith("esprit"):
            return ESPRIT(system_model=self.system_model)
        if name.startswith("music"):
            return MUSIC(system_model=self.system_model,
                         estimation_parameter="angle",
                         use_virtual_array_for_sparse=True)
        raise ValueError(f"SRL: unknown subspace_method '{name}'. "
                         f"Valid options: 'music', 'esprit'.")

    # ------------------------------------------------------------------
    # Forward-pass helpers
    # ------------------------------------------------------------------

    def _sla_sample_covariance(self, x: torch.Tensor) -> torch.Tensor:
        """Compute sample covariance of physical-array snapshots.

        Parameters
        ----------
        x : [B, N, T] complex

        Returns
        -------
        R_hat : [B, N, N] complex
        """
        T = x.shape[-1]
        return (x @ x.conj().transpose(-1, -2)) / T

    def _complex_to_2channel(self, R: torch.Tensor) -> torch.Tensor:
        """Split a complex covariance matrix into a 2-channel real tensor.

        Parameters
        ----------
        R : [B, N, N] complex

        Returns
        -------
        out : [B, 2, N, N] real
        """
        return torch.stack([R.real, R.imag], dim=1)

    def get_learned_covariance(self, x: torch.Tensor, phase: str = "train") -> torch.Tensor:
        """Map raw snapshots to an M×M virtual-ULA Gram matrix.

        Parameters
        ----------
        x : [B, N, T] complex
        phase : str  (unused; kept for API parity with other models)

        Returns
        -------
        G : [B, M, M] complex64, Hermitian PSD
        """
        x = x.to(torch.complex64)
        R_sla = self._sla_sample_covariance(x)       # [B, N, N] complex64
        R_in = self._complex_to_2channel(R_sla)      # [B, 2, N, N] float32
        G = self.backbone(R_in.real)                 # [B, M, M] complex64
        return G

    def _ula_target_covariance(self, angles: torch.Tensor) -> torch.Tensor:
        """Build noiseless virtual-ULA covariance from ground-truth DoAs.

        Uses equal unit source powers (matches paper default).

        Parameters
        ----------
        angles : [B, k] radians (one row per sample)

        Returns
        -------
        R_0 : [B, M, M] complex64
        """
        pos = self.ula_positions.to(angles.device)                          # [M]
        # Convention: exp(-j * π * pos[m] * sin(θ_j)) — matches MUSIC search grid
        # (MUSIC uses exp(-2j*π*d*array*sin(θ)) with d=0.5, giving exp(-j*π*m*sin(θ)))
        # ESPRIT also recovers the correct angle with this convention.
        phase = torch.pi * pos[None, :, None] * torch.sin(angles[:, None, :])  # [B, M, k]
        A = torch.exp(-1j * phase).to(torch.complex64)                         # [B, M, k]
        return A @ A.conj().transpose(-1, -2)                                  # [B, M, M]

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def geodesic_subspace_loss(self, predicted_gram, target_cov, k):
        # Geodesic (Grassmann) distance between the top-k signal subspaces of the
        # predicted Gram matrix and the target ULA covariance:
        #     sqrt( sum_i acos(sigma_i)^2 )   averaged over the batch,
        # where sigma_i are the singular values of U_target^H @ U_pred (the
        # cosines of the principal angles between the two subspaces).
        #
        # complex64 throughout (matching the official implementation); no diagonal
        # perturbation is added to the predicted Gram before the eigendecomposition.
        # Gradients flow through the predicted Gram and its eigendecomposition; the
        # target eigendecomposition is a fixed label and is detached from autograd.
        G = predicted_gram.to(torch.complex64)
        _, AQ = torch.linalg.eigh(G)  # [B, M, M] — predicted branch, grad flows
        with torch.no_grad():
            _, BQ = torch.linalg.eigh(target_cov.to(torch.complex64))  # target label

        A = AQ[..., -k:]  # [B, M, k] predicted signal subspace
        B_vecs = BQ[..., -k:]  # [B, M, k] target signal subspace
        _, S, _ = torch.linalg.svd(A.conj().transpose(-1, -2) @ B_vecs)  # [B, k]
        eps_acos = 1e-7  # float32-appropriate guard for acos near +-1
        S = torch.clamp(S, -1.0 + eps_acos, 1.0 - eps_acos)
        theta = torch.acos(S)
        return torch.sqrt((theta ** 2).sum(dim=-1)).mean()

    # ------------------------------------------------------------------
    # Pipeline hooks
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, num_sources: int, phase: str = "train"):
        """Extract DoA predictions using the configured subspace method.

        Parameters
        ----------
        x           : [B, N, T] complex
        num_sources : int — source count (constant within a batch)
        phase       : "train" | "test"  (selects subspace method instance)

        Returns
        -------
        (doa_prediction, source_estimation, order_loss)
        """
        G = self.get_learned_covariance(x, phase)          # [B, M, M]
        method = (self.subspace_method if phase == "train"
                  else self.test_subspace_method)

        # MUSIC / ESPRIT return (doa_prediction, source_estimation, order_loss)
        doa_prediction, source_estimation, order_loss = method(G.to(torch.complex128), num_sources)

        return doa_prediction, source_estimation, order_loss

    def training_step(self, batch):
        """Geodesic subspace loss on a single batch.

        Parameters
        ----------
        batch : tuple (x, sources_num, angles)

        Returns
        -------
        scalar loss tensor
        """
        x, sources_num, angles = self._prepare_batch(batch)
        G = self.get_learned_covariance(x, phase="train")   # [B, M, M]
        R0 = self._ula_target_covariance(angles)            # [B, M, M]
        k = int(sources_num.item())
        return self.geodesic_subspace_loss(G, R0, k)

    @torch.no_grad()
    def validation_step(self, batch):
        """Same geodesic loss as training, without gradient tracking."""
        return self.training_step(batch)

    @torch.no_grad()
    def test_step(self, batch):
        """DoA prediction + RMSPE evaluation.

        Returns
        -------
        (loss, acc)  when the estimator provides source-count estimates, else scalar loss
        """
        x, sources_num, angles = self._prepare_batch(batch)
        doa_prediction, source_estimation, _ = self(x, sources_num, phase="test")
        # Move predictions to the labels' device.
        doa_prediction = doa_prediction.to(angles.device)
        loss = self.test_criterion(doa_prediction, angles)
        if source_estimation is not None:
            acc = torch.sum(
                source_estimation ==
                sources_num * torch.ones_like(source_estimation).float()
            ).item()
            return loss, acc
        return loss

    # ------------------------------------------------------------------
    # Auxiliary setters (parity with PC_DUNES / SubspaceNet)
    # ------------------------------------------------------------------

    def set_test_criteria(self, test_criterion):
        if isinstance(test_criterion, nn.Module):
            self.test_criterion = test_criterion
        else:
            self.test_criterion = set_criterions(test_criterion, self.system_model.array)[0]

    def set_test_subspace_method(self, name: str):
        self.test_subspace_method = self._build_subspace_method(name)

    # ------------------------------------------------------------------
    # Naming (inherits from ParentModel; override for a shorter alias)
    # ------------------------------------------------------------------

    def get_model_params(self):
        return None