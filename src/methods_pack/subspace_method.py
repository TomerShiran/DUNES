import torch
import torch.nn as nn

import numpy as np
import warnings
from src.utils import device, diag_loading
from src.system_model import SystemModel


class SubspaceMethod(nn.Module):
    def __init__(self, system_model: SystemModel, model_order_estimation:str = None, issm_l_eval: int = 2):
        super(SubspaceMethod, self).__init__()
        self.system_model = system_model
        self.eigen_threshold = nn.Parameter(torch.tensor(0.18), requires_grad=True)
        self.normalized_eigenvals = None
        self.model_order_estimation = model_order_estimation
        self.issm_l_eval = issm_l_eval  # ISSM invariances at eval; L=1 detects up to N-2 sources
        # When True the CE order term is also emitted in eval mode, so the validation
        # loss matches the training loss (RMSPE + lambda_order * CE) and early stopping
        # / best-checkpoint selection see the enumeration objective. Owners set it; the
        # enumeration eval builds its own estimator and keeps the default.
        self.order_loss_in_eval = False

    def subspace_separation(self,
                            covariance: torch.Tensor,
                            number_of_sources: torch.tensor = None) \
            -> (torch.Tensor, torch.Tensor, torch.Tensor, torch.tensor):
        """

        Args:
            covariance:
            number_of_sources:

        Returns:
            the signal ana noise subspaces, both as torch.Tensor().
        """
        covariance = diag_loading(covariance, training=self.training)  # For training stability in low SNR
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        sorted_idx = torch.argsort(torch.real(eigenvalues), descending=True)
        sorted_eigvectors = torch.gather(eigenvectors, 2,
                                         sorted_idx.unsqueeze(-1).expand(-1, -1, covariance.shape[-1]).transpose(1, 2))
        # number of sources estimation
        source_estimation, l_eig = self.estimate_number_of_sources(eigenvalues, eigenvectors_sorted=sorted_eigvectors,
                                                                   number_of_sources=number_of_sources)
        if number_of_sources is None:
            warnings.warn("Number of sources is not defined, using the number of sources estimation.")
        # if source_estimation == sorted_eigvectors.shape[2]:
        #     source_estimation -= 1
            signal_subspace = sorted_eigvectors[:, :, :source_estimation]
            noise_subspace = sorted_eigvectors[:, :, source_estimation:]
        else:
            signal_subspace = sorted_eigvectors[:, :, :number_of_sources]
            noise_subspace = sorted_eigvectors[:, :, number_of_sources:]

        return signal_subspace.to(device), noise_subspace.to(device), source_estimation, l_eig

    def estimate_number_of_sources(self, eigenvalues, eigenvectors_sorted: torch.Tensor = None,
                                   number_of_sources: int = None):
        """

        Args:
            eigenvalues:

        Returns:

        """
        B = eigenvalues.shape[0]
        sorted_eigenvals = torch.sort(torch.real(eigenvalues), descending=True, dim=1).values
        self.normalized_eigenvals = sorted_eigenvals
        l_eig = None

        moe =  None if self.model_order_estimation is None else self.model_order_estimation.lower()
        if self.model_order_estimation is None:
            return None, None

        elif moe.startswith("threshold"):
            self.normalized_eigenvals = sorted_eigenvals / sorted_eigenvals[:, 0][:, None]
            source_estimation = torch.linalg.norm(
                nn.functional.relu(
                    self.normalized_eigenvals - self.__get_eigen_threshold() * torch.ones_like(
                        self.normalized_eigenvals)),
                dim=1, ord=0).to(torch.int)
            # return regularization term if training
            if self.training:
                l_eig = self.eigen_regularization(number_of_sources)
            return source_estimation, l_eig

        elif moe == "issm":
            if eigenvectors_sorted is None:
                raise ValueError("ISSM requires eigenvectors_sorted (sorted eigenvectors of covariance).")
            # The CE label must stay on a finite-score hypothesis, so whenever the order
            # term is emitted the L=1 scores are used (L=1 covers k <= U-2).
            L = 1 if (self.training or self.order_loss_in_eval) else self.issm_l_eval
            scores = self.issm_scores_all_k(eigenvectors_sorted=eigenvectors_sorted, L=L)



        elif moe in ["mdl", "aic", "sorte"]:
            scores = []
            for m in range(1, eigenvalues.shape[1]):  # hypotheses m=1..p-1
                m_t = torch.tensor(m, device=device)
                scores.append(self.hypothesis_testing(sorted_eigenvals, m_t))  # (B,)

        else:
            raise ValueError(
                f"SubspaceMethod.estimate_number_of_sources: method {self.model_order_estimation.lower()} is not recognized.")

        if isinstance(scores, list):  # ISSM already returns a (B, p-1) tensor
            scores = torch.stack(scores, dim=1)  # (B, p-1)

        # inference: pick argmin
        source_estimation = (torch.argmin(scores, dim=1) + 1).to(torch.int)

        if (self.training or self.order_loss_in_eval) and (number_of_sources is not None):
            logits = -scores  # lower score => higher logit
            labels = torch.full((B,), number_of_sources - 1, dtype=torch.long, device=logits.device)  # because hypotheses start at m=1
            l_eig = torch.nn.functional.cross_entropy(logits, labels)
            if not self.training and not torch.isfinite(l_eig):
                # Eval has no diagonal dither, so a degenerate reconstruction (e.g. an
                # all-zero covariance early in training) can score every hypothesis as
                # +inf -> NaN. Drop the term instead of poisoning the validation loss
                # that drives early stopping. In training an inf is a real config error
                # (SORTE labelled at M >= U-2) and is deliberately left to surface.
                l_eig = None

        return source_estimation, l_eig

    def hypothesis_testing(self, eigenvalues, number_of_sources):
        moe = self.model_order_estimation.lower()
        M = number_of_sources
        N_eff = eigenvalues.shape[1]  # the covariance dimension actually used

        if moe in ["mdl", "aic"]:
            # extract the number of snapshots and the number of antennas
            T = self.system_model.params.T
            # calculate the number of degrees of freedom
            ll = self.get_ll(eigenvalues, M)
            if moe == "mdl":
                return ll + 0.5 * M *(2*N_eff - M) * np.log(T)
            elif moe == "aic":
                return 2 * ll + 2 * M *(2*N_eff - M)


        elif moe == "sorte":
            if M >= N_eff - 2:
                return torch.full((eigenvalues.shape[0],), float("inf"), device=eigenvalues.device)

            gaps = eigenvalues[:, :-1] - eigenvalues[:, 1:]  # Δ_i, shape (batch, N‑1)
            # Denominator uses gaps_i for i = K…N‑2 ⇒ slice from K‑1
            den_gaps = gaps[:, M - 1:]
            # Numerator uses gaps_i for i = K+1… ⇒ slice from K
            num_gaps = gaps[:, M:]

            den_var = torch.var(den_gaps, dim=1, unbiased=False)
            num_var = torch.var(num_gaps, dim=1, unbiased=False)

            ratio = torch.where(den_var == 0,
                                torch.full_like(den_var, float("inf")),
                                num_var / den_var)
            return ratio

    def get_ll(self, eigenvalues, M):
        T = self.system_model.params.T

        N = eigenvalues.shape[1]   # the covariance dimension actually used

        noise_eigs = torch.clamp(eigenvalues[:, M:], min=1e-12)
        ll = -T * torch.sum(torch.log(noise_eigs), dim=1) + T * (N - M) * torch.log(
            torch.mean(noise_eigs, dim=1))
        return ll

    def issm_scores_all_k(self, eigenvectors_sorted: torch.Tensor, L: int = 2, eps: float = 1e-6) -> torch.Tensor:
        """
        Efficient ISSM: returns scores for ALL hypotheses k=1..N-1 in one call.

        eigenvectors_sorted: (B, N, N) eigenvectors sorted (descending eigenvalues)
        L: number of invariances (1 is fast; 2 is paper-style multi-invariance)
        eps: diagonal loading for kxk Gram matrices

        Returns:
            scores: (B, N-1) where scores[:, k-1] corresponds to hypothesis k.
        """
        U = eigenvectors_sorted
        B, N, _ = U.shape
        dev = U.device
        dtype = U.dtype

        # scores for k=1..N-1
        scores = torch.zeros((B, N - 1), device=dev, dtype=torch.float32)

        # pre-build identity for diag loading (max size)
        I_full = torch.eye(N, device=dev, dtype=dtype).unsqueeze(0)  # (1,N,N)

        for l in range(1, L + 1):
            # Need k <= N-l-1 (otherwise subarray length N-l is not enough)
            # For invalid k, we’ll set score to +inf later.

            A_all = U[:, :N - l, :]  # (B, N-l, N)
            C_all = U[:, l:, :]  # (B, N-l, N)

            # Precompute full Gram blocks once per l
            G1 = A_all.conj().transpose(-2, -1) @ A_all  # (B, N, N)
            G2 = C_all.conj().transpose(-2, -1) @ C_all  # (B, N, N)
            M = A_all.conj().transpose(-2, -1) @ C_all  # (B, N, N)

            # loop over k but only cheap kxk solves
            for k in range(1, N):  # k=1..N-1
                if (N - l) <= k:
                    scores[:, k - 1] = float("inf")
                    continue

                G1k = G1[:, :k, :k] + eps * I_full[:, :k, :k]
                G2k = G2[:, :k, :k] + eps * I_full[:, :k, :k]
                Mk = M[:, :k, :k]

                # tr(Pa Pc) = tr(G1^{-1} M G2^{-1} M^H)
                # Compute X = G1^{-1} M, Y = G2^{-1} M^H
                X = torch.linalg.solve(G1k, Mk)  # (B,k,k)
                Y = torch.linalg.solve(G2k, Mk.conj().transpose(-2, -1))  # (B,k,k)

                # fro2 = real(trace(X @ Y))
                XY = X @ Y
                fro2 = torch.real(torch.diagonal(XY, dim1=-2, dim2=-1).sum(dim=-1))  # (B,)

                scores[:, k - 1] += (2.0 * k - 2.0 * fro2).to(torch.float32)

        return scores

    def get_noise_subspace(self, covariance: torch.Tensor, number_of_sources: int):
        """

        Args:
            covariance:
            number_of_sources:

        Returns:

        """
        _, noise_subspace, _, _ = self.subspace_separation(covariance, number_of_sources)
        return noise_subspace

    def eigen_regularization(self, number_of_sources: int):
        """

        Args:
            normalized_eigenvalues:
            number_of_sources:

        Returns:

        """
        l_eig = (self.normalized_eigenvals[:, number_of_sources - 1] - self.__get_eigen_threshold()) * \
                (self.normalized_eigenvals[:, number_of_sources] - self.__get_eigen_threshold())
        # l_eig = torch.sum(l_eig)
        return l_eig

    def __get_eigen_threshold(self):
        return self.eigen_threshold
