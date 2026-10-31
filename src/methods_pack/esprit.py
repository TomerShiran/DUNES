import warnings

import torch
from torch import Tensor

from src.methods_pack.subspace_method import SubspaceMethod
from src.system_model import SystemModel


class ESPRIT(SubspaceMethod):
    def __init__(self, system_model: SystemModel, model_order_estimation:str = None, issm_l_eval: int = 2):
        super().__init__(system_model, model_order_estimation, issm_l_eval=issm_l_eval)

    def forward(self, cov: torch.Tensor, number_of_sources: torch.tensor) -> tuple[Tensor, Tensor, Tensor]:
        # get the signal subspace
        signal_subspace, _, sources_estimation, regularization = self.subspace_separation(
            cov,
            number_of_sources=number_of_sources
        )
        # create 2 overlapping matrices
        upper = signal_subspace[:, :-1]
        lower = signal_subspace[:, 1:]
        try:
            phi = torch.linalg.lstsq(upper, lower)[0]  # identical to pinv(A) @ B but faster and stable.
        except torch.linalg.LinAlgError:
            # On CUDA lstsq only has the full-rank 'gels' driver, so one degenerate
            # covariance in the batch (e.g. a collapsed learned covariance) raises and
            # kills the whole run. pinv is SVD-based and gives the same minimum-norm
            # solution, so full-rank batches are unaffected.
            warnings.warn("ESPRIT: rank-deficient signal subspace in batch, "
                          "falling back to pinv for this batch.")
            phi = torch.linalg.pinv(upper) @ lower
        eigvalues = torch.linalg.eigvals(phi)
        eigvals_phase = torch.angle(eigvalues)
        prediction = -1 * torch.arcsin((1 / torch.pi) * eigvals_phase)

        return prediction, sources_estimation, regularization

    def __str__(self):
        return "esprit"
