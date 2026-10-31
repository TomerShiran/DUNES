import warnings

import numpy as np
import torch
import matplotlib.pyplot as plt
import scipy as sc

from src.system_model import SystemModel
from src.methods_pack.subspace_method import SubspaceMethod
from src.utils import device


class MUSIC(SubspaceMethod):
    """
    MUSIC DoA estimation (far field; the only estimation parameter is "angle").
    """

    def __init__(self, system_model: SystemModel, estimation_parameter: str, use_virtual_array_for_sparse: bool = False):
        """

        Args:
            system_model:
            estimation_parameter:
        """
        super().__init__(system_model)
        self.estimation_params = estimation_parameter
        self.use_virtual_array_for_sparse = use_virtual_array_for_sparse
        self.angels = None
        self.search_grid = None
        self.music_spectrum = None
        self.cell_size = None
        self.__define_grid_params()
        self.__init_cells()
        self.set_search_grid()
        self.noise_subspace = None

    def forward(self, cov: torch.Tensor, number_of_sources: int, is_soft: bool = True):
        """

        Parameters
        ----------
        cov - the covariance tensor to preform the MUSIC one. size: BatchSizeX#SensorsX#Sensors
        is_soft - decide if using hard-decision(peak finder) or soft-decision(the approximated peak finder which is differentiable)

        Returns
        -------
        (predicted angles, source-number estimation, eigen regularization)
        """

        M = number_of_sources
        _, noise_subspace, source_estimation, eigen_regularization = self.subspace_separation(cov.to(torch.complex128), M)
        inverse_spectrum = self.get_inverse_spectrum(noise_subspace.to(device)).to(device)
        # Clamp to avoid division by zero (which produces inf and breaks plotting)
        inverse_spectrum = torch.clamp(inverse_spectrum, min=1e-12)
        self.music_spectrum = 1 / inverse_spectrum
        params = self.peak_finder(M)
        return params, source_estimation, eigen_regularization

    def get_inverse_spectrum(self, noise_subspace: torch.Tensor):
        """

        Parameters
        ----------
        noise_subspace - the noise related subspace vectors of size BatchSizex#SENSORSx(#SENSORS-#SOURCES)

        Returns
        -------
        the 1D inverse spectrum: BatchSizex(length_search_grid)
        """
        var1 = torch.einsum("an, bnm -> bam", self.search_grid.conj().transpose(0, 1)[:, :noise_subspace.shape[1]],
                            noise_subspace)
        inverse_spectrum = torch.norm(var1, dim=2) ** 2
        return inverse_spectrum

    def peak_finder(self, source_number: int = None):
        """

        Parameters
        ----------
        is_soft: this boolean paramter will determine wether to use derivative approxamtion of the peak_finder for
         the training stage.

        Returns
        -------
        the predicted param(torch.Tensor) or params(tuple)
        """
        return self._peak_finder_1d(self.angels, source_number)

    def set_search_grid(self):
        self.__set_search_grid_far_field()

    def __set_search_grid_far_field(self):
        # Use real antenna pattern for physical-domain MUSIC when configured
        use_real_pattern = (
            not self.use_virtual_array_for_sparse
            and self.system_model.params.antenna_pattern is not None
            and getattr(self.system_model.params, 'use_pattern_for_music', True)
        )
        if use_real_pattern:
            angels_np = self.angels.cpu().numpy()                         # (K,) radians
            sv_matrix = self.system_model.steering_vec(angels_np)        # (K, N) complex
            self.search_grid = torch.tensor(sv_matrix.T,
                                            dtype=torch.complex128).to(device)  # (N, K)
            return

        if self.system_model.is_sparse_array and self.use_virtual_array_for_sparse:
            max_element = self.system_model.array.max()
            array = torch.arange(max_element + 1, dtype=torch.float64)[:, None].to(device)
            array_size = max_element + 1
        else:
            # Physical Array (can be Sparse / ULA)
            array = torch.Tensor(self.system_model.array[:, None]).to(torch.float64).to(device)
            array_size = self.system_model.params.N

        theta = self.angels[:, None]
        time_delay = torch.einsum("nm, na -> na",
                                  array,
                                  torch.sin(theta).repeat(1, array_size).T
                                  * self.system_model.dist_array_elems["NarrowBand"])
        self.search_grid = torch.exp(-2 * 1j * torch.pi * time_delay)


    def plot_spectrum(self, highlight_corrdinates=None, batch: int = 0, method: str = "heatmap", title: str = None):
        self._plot_1d_spectrum(highlight_corrdinates, batch, title=title)

    def _peak_finder_1d(self, search_space, source_number: int = None):
        if source_number is None:
            source_number = self.system_model.params.M

        batch_size = self.music_spectrum.shape[0]

        peaks = torch.zeros(batch_size, source_number, dtype=torch.int64, device=device)
        for batch in range(batch_size):
            music_spectrum = self.music_spectrum[batch].cpu().detach().numpy().squeeze()
            # Find spectrum peaks
            peaks_tmp = sc.signal.find_peaks(music_spectrum)[0]
            if len(peaks_tmp) < source_number:
                warnings.warn(f"MUSIC._peak_finder_1d: No peaks were found! taking max values instead.")
                # random_peaks = np.random.randint(0, search_space.shape[0], (source_number - peaks_tmp.shape[0],))
                random_peaks = torch.topk(torch.from_numpy(music_spectrum), source_number - peaks_tmp.shape[0],
                                          largest=True).indices.cpu().detach().numpy()
                peaks_tmp = np.concatenate((peaks_tmp, random_peaks))
            # Sort the peak by their amplitude
            sorted_peaks = peaks_tmp[np.argsort(music_spectrum[peaks_tmp])[::-1]]
            peaks[batch] = torch.from_numpy(sorted_peaks[0:source_number]).to(device)
        if not self.training:
            # if the model is not in training mode, return the peaks
            return search_space[peaks]
        else:
            return self.__maskpeak_1d(peaks, search_space, source_number)


    def __maskpeak_1d(self, peaks, search_space, source_number: int = None):

        batch_size = self.music_spectrum.shape[0]
        soft_decision = torch.zeros(batch_size, source_number, dtype=torch.float64, device=device)
        top_indxs = peaks.to(device)

        for source in range(source_number):
            cell_idx = (top_indxs[:, source][:, None]
                        - self.cell_size
                        + torch.arange(2 * self.cell_size + 1, dtype=torch.long, device=device))
            cell_idx %= self.music_spectrum.shape[1]
            cell_idx = cell_idx.reshape(batch_size, -1, 1)
            metrix_thr = torch.gather(self.music_spectrum.unsqueeze(-1).expand(-1, -1, cell_idx.size(-1)), 1,
                                      cell_idx).requires_grad_(True)
            soft_max = torch.softmax(metrix_thr, dim=1)
            soft_decision[:, source][:, None] = torch.einsum("bms, bms -> bs", search_space[cell_idx], soft_max).to(
                device)

        return soft_decision


    def __define_grid_params(self):
        if self.system_model.params.field_type.startswith("Far"):
            # if it's the Far field case, need to init angles range.
            doa_range = np.deg2rad(self.system_model.params.doa_range)
            self.angels = torch.arange(doa_range[0], doa_range[1], torch.pi / 2880, device=device,
                                       dtype=torch.float64).requires_grad_(True).to(torch.float64)
        else:
            raise ValueError(f"MUSIC.__define_grid_params: Unrecognized field type for MUSIC class init stage,"
                             f" got {self.system_model.params.field_type} but only Far is supported.")

    def __init_cells(self):

        if self.estimation_params == "angle":
            self.cell_size = int(self.angels.shape[0] * 0.3)

        if self.cell_size is not None:
            if self.cell_size % 2 == 0:
                self.cell_size += 1

    def _plot_1d_spectrum(self, highlight_corrdinates, batch, title: str = None):
        if self.estimation_params == "angle":
            x = np.rad2deg(self.angels.detach().cpu().numpy())
            x_label = "angle [deg]"
        else:
            raise ValueError(f"MUSIC._plot_1d_spectrum: No such option for param estimation.")
        y = self.music_spectrum[batch].detach().cpu().numpy()
        plt.figure()
        plt.plot(x, y.T, label="Music Spectrum")
        if highlight_corrdinates is not None:
            gt_cordinates = np.rad2deg(highlight_corrdinates[batch].detach().cpu().numpy())
            for idx, dot in enumerate(gt_cordinates):
                lbl = "Ground Truth" if idx == 0 else "_nolegend_"
                plt.vlines(dot, np.min(y), np.max(y), colors='r', linestyles='dashed', label=lbl)
        plt.title(title or "MUSIC SPECTRUM")
        plt.grid()
        plt.ylabel("Spectrum power")
        plt.xlabel(x_label)
        plt.legend()
        plt.show()


    def __str__(self):
        return f"music_{self.estimation_params}"
