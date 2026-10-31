"""
SubspaceNet_V2: Experimental variant

Key differences from SubspaceNet:
1. L2 normalization instead of SpectralNormalization (configurable)
2. Skip connections (U-Net style, configurable)
3. Optional extra encoder+decoder layer
4. Optional BatchNorm
Reference: https://github.com/ShlezingerLab/AI-Subspace-Methods
"""

import torch
import torch.nn as nn

from src.models_pack.parent_model import ParentModel
from src.system_model import SystemModel
from src.utils import (
    device,
    gram_diagonal_overload,
    SpectralNormalization,
    L2NormLayer,
    AntiRectifier,
    LearnableSkipConnection,
    MultipleInputIdentity,
)
from src.metrics.criterions import (
    EigenRegularizationLoss,
    MusicSpectrumAtTrueDoALoss,
    set_criterions,
)
from src.methods_pack.music import MUSIC
from src.methods_pack.esprit import ESPRIT


class SubspaceNet_V2(ParentModel):
    """
    SubspaceNet V2 - Experimental variant with architectural improvements.

    Features:
    - Configurable normalization (L2, spectral, or none)
    - Optional U-Net style skip connections
    - Optional extra encoder/decoder layers
    - Optional BatchNorm

    Parameters
    ----------
    tau : int
        Number of auto-correlation lags.
    diff_method : str
        Differentiable subspace method ('esprit', 'music').
    system_model : SystemModel
        System model containing array and signal parameters.
    field_type : str
        Field type (only 'Far' is supported).
    eigen_regularization_weight : float
        Weight for eigen-regularization loss.
    criterion : str
        Loss criterion name.
    norm_type : str
        Normalization type: 'l2', 'spectral', or 'none'.
    use_skip : bool
        Whether to use skip connections.
    use_extra_layers : bool
        Whether to add extra encoder/decoder layers.
    use_batchnorm : bool
        Whether to use BatchNorm layers.
    dropout_p : float
        Dropout probability.
    skip_alpha : float
        Initial alpha value for learnable skip connections.
    """

    def __init__(
        self,
        tau: int,
        diff_method: str = "esprit",
        system_model: SystemModel = None,
        field_type: str = "Far",
        eigen_regularization_weight: float = 0,
        criterion: str = "rmspe",
        norm_type: str = "l2",
        use_skip: bool = True,
        use_extra_layers: bool = False,
        use_batchnorm: bool = False,
        dropout_p: float = 0.15,
        skip_alpha: float = 0.1,
    ):
        super(SubspaceNet_V2, self).__init__(system_model)

        # Store config
        self.tau = tau
        self.N = self.system_model.params.N
        self.field_type = field_type
        self.norm_type = norm_type
        self.use_skip = use_skip
        self.use_extra_layers = use_extra_layers
        self.use_batchnorm = use_batchnorm
        self.dropout_p = dropout_p
        self.skip_alpha = skip_alpha

        # Set criterion
        self.criterion = set_criterions(
            criterion.lower(),
            system_model.array,
            system_model.dist_array_elems["NarrowBand"]
        )[0]
        self.test_criterion = self.criterion

        # Eigen regularization
        self._eigen_regularization = EigenRegularizationLoss(eigen_regularization_weight)

        # Build architecture
        self._build_encoder()
        self._build_decoder()
        self._build_skip_connections()
        self._build_normalization()

        # Activation and regularization
        self.anti_rect = AntiRectifier()
        self.dropout = nn.Dropout(self.dropout_p)

        # Set differentiable subspace method
        self.diff_method = None
        self.set_diff_method(diff_method, system_model)

    def _build_encoder(self):
        """Build encoder (convolutional) layers."""
        # Encoder path: input [B, tau, 2N, N]
        # conv1: tau -> 16 channels
        self.conv1 = nn.Conv2d(self.tau, 16, kernel_size=2)
        # After anti_rectifier: 16 -> 32 channels
        # conv2: 32 -> 32 channels
        self.conv2 = nn.Conv2d(32, 32, kernel_size=2)
        # After anti_rectifier: 32 -> 64 channels
        # conv3: 64 -> 64 channels
        self.conv3 = nn.Conv2d(64, 64, kernel_size=2)
        # After anti_rectifier: 64 -> 128 channels

        if self.use_extra_layers:
            # Extra encoder layer: 128 -> 128 channels
            self.conv4 = nn.Conv2d(128, 128, kernel_size=2)
            # After anti_rectifier: 128 -> 256 channels

        # Optional BatchNorm
        if self.use_batchnorm:
            self.bn_conv1 = nn.BatchNorm2d(16)
            self.bn_conv2 = nn.BatchNorm2d(32)
            self.bn_conv3 = nn.BatchNorm2d(64)
            if self.use_extra_layers:
                self.bn_conv4 = nn.BatchNorm2d(128)

    def _build_decoder(self):
        """Build decoder (transposed convolution) layers."""
        if self.use_extra_layers:
            # Extra decoder layer: 256 -> 64 channels
            self.deconv1 = nn.ConvTranspose2d(256, 64, kernel_size=2)
            # After anti_rectifier: 64 -> 128 channels
            # deconv2: 128 -> 32 channels
            self.deconv2 = nn.ConvTranspose2d(128, 32, kernel_size=2)
        else:
            # deconv2: 128 -> 32 channels (first decoder layer)
            self.deconv2 = nn.ConvTranspose2d(128, 32, kernel_size=2)

        # After anti_rectifier: 32 -> 64 channels
        # deconv3: 64 -> 16 channels
        self.deconv3 = nn.ConvTranspose2d(64, 16, kernel_size=2)
        # After anti_rectifier: 16 -> 32 channels
        # deconv4: 32 -> 1 channel (output)
        self.deconv4 = nn.ConvTranspose2d(32, 1, kernel_size=2)

        # Optional BatchNorm for decoder
        if self.use_batchnorm:
            if self.use_extra_layers:
                self.bn_deconv1 = nn.BatchNorm2d(64)
            self.bn_deconv2 = nn.BatchNorm2d(32)
            self.bn_deconv3 = nn.BatchNorm2d(16)

    def _build_skip_connections(self):
        """Build skip connection modules."""
        if self.use_skip:
            # Skip connections: encoder output -> decoder input
            # Match the channel dimensions after anti_rectifier
            self.skip1 = LearnableSkipConnection(alpha=self.skip_alpha)  # conv1 -> deconv3
            self.skip2 = LearnableSkipConnection(alpha=self.skip_alpha)  # conv2 -> deconv2
            if self.use_extra_layers:
                self.skip3 = LearnableSkipConnection(alpha=self.skip_alpha)  # conv3 -> deconv1
            # Skip connection from empirical covariance (input) to output
            self.skip_input = LearnableSkipConnection(alpha=self.skip_alpha)
        else:
            # No-op skip connections
            self.skip1 = MultipleInputIdentity()
            self.skip2 = MultipleInputIdentity()
            if self.use_extra_layers:
                self.skip3 = MultipleInputIdentity()
            self.skip_input = MultipleInputIdentity()

    def _build_normalization(self):
        """Build normalization layer based on norm_type."""
        if self.norm_type == "l2":
            # L2 normalize the complex covariance matrix
            self.norm_layer = L2NormLayer(dim=(1, 2), eps=1e-8)
        elif self.norm_type == "spectral":
            self.norm_layer = SpectralNormalization(eps=1e-12)
        else:
            # No normalization
            self.norm_layer = nn.Identity()

    def pre_processing(self, x):
        """
        Preprocess input signal to auto-correlation tensor.

        The input data is a complex signal of size [batch, N, T] and the output
        is a real tensor of size [batch, tau, 2N, N] containing stacked real/imag
        parts of lagged auto-correlations.

        Args:
            x: Complex input tensor [B, N, T]

        Returns:
            Rx_tau: Auto-correlation tensor [B, tau, 2N, N]
        """
        batch_size = x.shape[0]
        Rx_tau = torch.zeros(batch_size, self.tau, 2 * self.N, self.N, device=device)

        # Center the data
        meu = torch.mean(x, dim=-1, keepdim=True).to(device)
        center_x = x - meu
        if center_x.dim() == 2:
            center_x = center_x[None, :, :]

        # Compute lagged auto-correlations
        for i in range(self.tau):
            x1 = center_x[:, :, :center_x.shape[-1] - i].to(torch.complex128)
            x2 = torch.conj(center_x[:, :, i:]).transpose(1, 2).to(torch.complex128)
            Rx_lag = torch.einsum("BNT, BTM -> BNM", x1, x2) / (center_x.shape[-1] - i - 1)
            # Stack real and imaginary parts
            Rx_lag = torch.cat((torch.real(Rx_lag), torch.imag(Rx_lag)), dim=1)
            Rx_tau[:, i, :, :] = Rx_lag

        return Rx_tau

    def get_learned_covariance(self, X: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to produce surrogate covariance matrix.

        Args:
            X: Input tensor [B, N, T]

        Returns:
            Rz: Surrogate covariance matrix [B, N, N], complex
        """
        # Preprocess: [B, N, T] -> [B, tau, 2N, N]
        x = self.pre_processing(X)
        N = x.shape[-1]
        self.batch_size = x.shape[0]

        # Extract empirical covariance from first lag (for input skip connection)
        # x[:, 0, :N, :] is real part, x[:, 0, N:, :] is imaginary part
        empirical_cov = torch.complex(x[:, 0, :N, :], x[:, 0, N:, :])  # [B, N, N]

        # ========== ENCODER ==========
        # Conv block 1
        e1 = self.conv1(x)
        if self.use_batchnorm:
            e1 = self.bn_conv1(e1)
        e1_act = self.anti_rect(e1)  # [B, 32, H1, W1]

        # Conv block 2
        e2 = self.conv2(e1_act)
        if self.use_batchnorm:
            e2 = self.bn_conv2(e2)
        e2_act = self.anti_rect(e2)  # [B, 64, H2, W2]

        # Conv block 3
        e3 = self.conv3(e2_act)
        if self.use_batchnorm:
            e3 = self.bn_conv3(e3)
        e3_act = self.anti_rect(e3)  # [B, 128, H3, W3]

        if self.use_extra_layers:
            # Conv block 4 (extra)
            e4 = self.conv4(e3_act)
            if self.use_batchnorm:
                e4 = self.bn_conv4(e4)
            e4_act = self.anti_rect(e4)  # [B, 256, H4, W4]
            bottleneck = e4_act
        else:
            bottleneck = e3_act

        # ========== DECODER ==========
        if self.use_extra_layers:
            # Deconv block 1 (extra)
            d1 = self.deconv1(bottleneck)
            if self.use_batchnorm:
                d1 = self.bn_deconv1(d1)
            # Skip connection from e3
            if self.use_skip:
                d1 = self.skip3(d1, e3)
            d1_act = self.anti_rect(d1)  # [B, 128, ...]

            # Deconv block 2
            d2 = self.deconv2(d1_act)
        else:
            # Deconv block 2 (first decoder layer when no extra layers)
            d2 = self.deconv2(bottleneck)

        if self.use_batchnorm:
            d2 = self.bn_deconv2(d2)
        # Skip connection from e2
        if self.use_skip:
            d2 = self.skip2(d2, e2)
        d2_act = self.anti_rect(d2)  # [B, 64, ...]

        # Deconv block 3
        d3 = self.deconv3(d2_act)
        if self.use_batchnorm:
            d3 = self.bn_deconv3(d3)
        # Skip connection from e1
        if self.use_skip:
            d3 = self.skip1(d3, e1)
        d3_act = self.anti_rect(d3)  # [B, 32, ...]

        # Dropout before final layer
        d3_act = self.dropout(d3_act)

        # Deconv block 4 (output)
        Rx = self.deconv4(d3_act)  # [B, 1, 2N, N]

        # Reshape: [B, 1, 2N, N] -> [B, 2N, N]
        Rx_View = Rx.view(Rx.size(0), Rx.size(2), Rx.size(3))

        # Split real and imaginary parts
        Rx_real = Rx_View[:, :N, :]  # [B, N, N]
        Rx_imag = Rx_View[:, N:, :]  # [B, N, N]
        Kx_tag = torch.complex(Rx_real, Rx_imag)  # [B, N, N]

        # Apply normalization
        Kx_tag = self.norm_layer(Kx_tag)

        # Apply Gram operation and diagonal loading
        Rz = gram_diagonal_overload(Kx=Kx_tag, eps=1e-3)  # [B, N, N]

        # Skip connection from empirical covariance to output
        Rz = self.skip_input(Rz, empirical_cov)

        return Rz

    def forward(self, x: torch.Tensor, sources_num: torch.Tensor = None):
        """
        Forward pass through SubspaceNet and differentiable subspace method.

        Args:
            x: Input tensor [B, N, T]
            sources_num: Number of sources

        Returns:
            Predictions from the differentiable subspace method
        """
        # Get surrogate covariance
        Rz = self.get_learned_covariance(x)

        if self.field_type == "Far":
            method_output = self.diff_method(Rz, sources_num)
            if isinstance(self.diff_method, ESPRIT):
                doa_prediction, sources_estimation, eigen_regularization = method_output
                return doa_prediction, sources_estimation, eigen_regularization
            elif isinstance(self.diff_method, MUSIC):
                doa_prediction, sources_estimation, eigen_regularization = method_output
                return doa_prediction, sources_estimation, eigen_regularization
            else:
                raise Exception(f"SubspaceNet_V2.forward: Method {self.diff_method} is not defined")

    def set_diff_method(self, diff_method: str, system_model):
        """
        Set the differentiable subspace method.

        Args:
            diff_method: Method name ('esprit', 'music')
            system_model: System model instance
        """
        if self.field_type == "Far":
            if diff_method.startswith("esprit"):
                self.diff_method = ESPRIT(system_model=system_model)
            elif diff_method.startswith("music"):
                self.diff_method = MUSIC(
                    system_model=system_model,
                    estimation_parameter="angle",
                    use_virtual_array_for_sparse=False
                )
            else:
                raise Exception(
                    f"SubspaceNet_V2.set_diff_method: Method {diff_method} is not defined "
                    f"for {self.field_type} scenario"
                )

    def get_model_params(self):
        """Get model parameters string."""
        return (
            f"tau={self.tau}_diff_method={self.diff_method}_"
            f"norm={self.norm_type}_skip={self.use_skip}_"
            f"extra={self.use_extra_layers}_bn={self.use_batchnorm}"
        )

    def training_step(self, batch):
        """Training step."""
        x, sources_num, angles = self._prepare_batch(batch)

        if isinstance(self.criterion, MusicSpectrumAtTrueDoALoss):
            Rz = self.get_learned_covariance(x)
            M = int(sources_num.item()) if torch.is_tensor(sources_num) else int(sources_num)
            Un = self.diff_method.get_noise_subspace(Rz, M)
            loss = self.criterion(Un, angles, num_sources=M)
            return loss, 0, Rz

        doa_prediction, sources_estimation, eigen_regularization = self(x, sources_num)
        loss = self.criterion(doa_prediction, angles)
        acc = self._eigen_regularization.source_estimation_accuracy(sources_num, sources_estimation)
        loss = self._eigen_regularization.get_regularized_loss(loss, eigen_regularization)
        return loss, acc, eigen_regularization

    def validation_step(self, batch):
        """Validation step."""
        x, sources_num, angles = self._prepare_batch(batch)

        if isinstance(self.criterion, MusicSpectrumAtTrueDoALoss):
            Rz = self.get_learned_covariance(x)
            M = int(sources_num.item()) if torch.is_tensor(sources_num) else int(sources_num)
            Un = self.diff_method.get_noise_subspace(Rz, M)
            loss = self.criterion(Un, angles, num_sources=M)
            return loss, 0

        doa_prediction, source_estimation, eigen_regularization = self(x, sources_num)
        loss = self.criterion(doa_prediction, angles)
        acc = self._eigen_regularization.source_estimation_accuracy(sources_num, source_estimation)
        return loss, acc

    def test_step(self, batch):
        """Test step."""
        x, sources_num, angles = self._prepare_batch(batch)

        if isinstance(self.test_criterion, MusicSpectrumAtTrueDoALoss):
            Rz = self.get_learned_covariance(x)
            M = int(sources_num.item()) if torch.is_tensor(sources_num) else int(sources_num)
            Un = self.diff_method.get_noise_subspace(Rz, M)
            loss = self.test_criterion(Un, angles, num_sources=M)
            return loss, 0

        doa_prediction, source_estimation, eigen_regularization = self(x, sources_num)
        loss = self.test_criterion(doa_prediction, angles)
        acc = self._eigen_regularization.source_estimation_accuracy(sources_num, source_estimation)
        return loss, acc

    def set_test_criteria(self, test_criterion):
        """Set the test criterion."""
        if isinstance(test_criterion, nn.Module):
            self.test_criterion = test_criterion
        else:
            self.test_criterion = set_criterions(test_criterion, self.system_model.array)[0]
