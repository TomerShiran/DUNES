import numpy as np
import torch
import matplotlib.pyplot as plt
from typing import Dict, Optional, List, Tuple, Union

from src.methods_pack.esprit import ESPRIT
from src.utils import device  # your global device


@torch.no_grad()
def evaluate_source_enumeration_multi(
    dataset,
    system_model,
    estimators: List[Tuple[str, str, int]],
    source: Union[torch.nn.Module, object],
    phase: str = "test",
    collect_spectra: bool = True,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[int, dict]]:
    """
    Score SEVERAL model-order estimators on the SAME reconstructed covariances.

    The covariance is computed once per batch and handed to every estimator, so the
    comparison is exact by construction (no re-reconstruction, and no re-running the
    expensive classical ADMM pass once per estimator).

    Parameters
    ----------
    dataset : DataLoader
        yields (x, sources_num, angles)
    system_model : SystemModel
    estimators : list of (key, moe_name, issm_l)
        `key` names the estimator in the returned dict; `moe_name` is one of
        "mdl" | "aic" | "sorte" | "issm" | "threshold..."; `issm_l` is the number of
        ISSM invariances (ignored by the other estimators).
    source : either
        - DNN model (e.g., PC_DUNES) that has get_learned_covariance(x, phase=...)
        - CovReconstructor object with __call__(x) -> cov
    phase : str
        forwarded to get_learned_covariance for DNN models
    collect_spectra : bool
        also accumulate the mean eigen-spectrum of the reconstructed covariance per
        true M (the diagnostic that shows whether a signal/noise plateau exists at all).

    Returns
    -------
    y_true : (N,) numpy int
    y_pred : {key: (N,) numpy int}
    spectra : {M: {"mean_normalized_eigenvalues": [...], "mean_trace": float,
                   "count": int}}   (empty when collect_spectra is False)
    """
    # Create subspace method instances ONLY for enumeration (clean separation): they
    # keep order_loss_in_eval=False, so no CE term is produced here.
    enum_estimators = []
    for key, moe_name, issm_l in estimators:
        est = ESPRIT(system_model, model_order_estimation=moe_name, issm_l_eval=issm_l)
        est.eval()
        est.to(device)
        enum_estimators.append((key, est))

    y_true_all = []
    y_pred_all: Dict[str, list] = {key: [] for key, _ in enum_estimators}
    spec_sum: Dict[int, np.ndarray] = {}
    spec_trace: Dict[int, float] = {}
    spec_count: Dict[int, int] = {}

    is_dnn = hasattr(source, "get_learned_covariance")

    for batch in dataset:
        x, sources_num, _angles = batch

        if x.dim() == 2:
            x = x.unsqueeze(0)
        x = x.to(device)

        # sources_num -> (B,) int
        if not torch.is_tensor(sources_num):
            sources_num = torch.tensor([sources_num])
        sources_num = sources_num.view(-1).to(torch.int64)

        # Compute covariance ONCE, then score it with every estimator
        if is_dnn:
            cov = source.get_learned_covariance(x, phase=phase)
        else:
            cov = source(x)

        # Ensure on correct device
        cov = cov.to(device)

        y_true_all.append(sources_num.detach().cpu())

        for key, est in enum_estimators:
            # Predict K using enumeration method
            _, _, k_hat, _ = est.subspace_separation(
                cov, number_of_sources=sources_num[0].detach().cpu())
            # k_hat is (B,) int
            y_pred_all[key].append(k_hat.detach().cpu().to(torch.int64))

        if collect_spectra:
            eigs = torch.linalg.eigvalsh(cov).real  # (B, U), ascending
            eigs = torch.flip(eigs, dims=[-1])      # descending
            trace = eigs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            eigs_n = (eigs / trace).detach().cpu().numpy()
            trace_np = trace.squeeze(-1).detach().cpu().numpy()
            m_np = sources_num.numpy()
            for m in np.unique(m_np):
                mask = m_np == m
                m = int(m)
                if m not in spec_sum:
                    spec_sum[m] = np.zeros(eigs_n.shape[-1], dtype=np.float64)
                    spec_trace[m] = 0.0
                    spec_count[m] = 0
                spec_sum[m] += eigs_n[mask].sum(axis=0)
                spec_trace[m] += float(trace_np[mask].sum())
                spec_count[m] += int(mask.sum())

    y_true = torch.cat(y_true_all, dim=0).numpy() if y_true_all else np.array([], dtype=np.int64)
    y_pred = {key: torch.cat(vals, dim=0).numpy() for key, vals in y_pred_all.items()}
    spectra = {
        m: {
            "mean_normalized_eigenvalues": (spec_sum[m] / spec_count[m]).tolist(),
            "mean_trace": spec_trace[m] / spec_count[m],
            "count": spec_count[m],
        }
        for m in sorted(spec_sum)
    }
    return y_true, y_pred, spectra


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[int]] = None,
    normalize: Optional[str] = None,  # None | "true" | "pred" | "all"
) -> Tuple[np.ndarray, List[int]]:
    """
    Returns confusion matrix and labels used.
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if labels is None:
        vals = np.unique(np.concatenate([y_true, y_pred]))
        labels = list(map(int, vals.tolist()))
    labels = list(map(int, labels))
    L = len(labels)
    idx = {k: i for i, k in enumerate(labels)}

    cm = np.zeros((L, L), dtype=np.float64)
    for t, p in zip(y_true, y_pred):
        t = int(t); p = int(p)
        if t in idx and p in idx:
            cm[idx[t], idx[p]] += 1.0

    if normalize == "true":
        denom = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, denom, out=np.zeros_like(cm), where=denom > 0)
    elif normalize == "pred":
        denom = cm.sum(axis=0, keepdims=True)
        cm = np.divide(cm, denom, out=np.zeros_like(cm), where=denom > 0)
    elif normalize == "all":
        denom = cm.sum()
        cm = cm / denom if denom > 0 else cm

    return cm, labels


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[int],
    title: str = "Source enumeration confusion matrix",
    normalize: Optional[str] = None,
    annotate: bool = True,
    save_path=None,
):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest")

    ax.set_title(title)
    ax.set_xlabel("Predicted #sources (K̂)")
    ax.set_ylabel("True #sources (K)")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Normalized" if normalize else "Count")

    if annotate:
        thresh = cm.max() * 0.5 if cm.size else 0.0
        fmt = ".2f" if normalize else "d"
        for i in range(len(labels)):
            for j in range(len(labels)):
                val = cm[i, j]
                txt = format(val, fmt) if normalize else str(int(val))
                ax.text(
                    j, i, txt,
                    ha="center", va="center",
                    color="white" if val > thresh else "black"
                )

    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(False)
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
    return fig, ax


def summarize_enum_results(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    acc = float(np.mean(y_true == y_pred)) if y_true.size > 0 else 0.0
    return {"acc": acc, "N": int(y_true.size)}


def per_true_m_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[int, float]:
    """Enumeration accuracy per TRUE number of sources."""
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    out: Dict[int, float] = {}
    for m in sorted(np.unique(y_true).tolist()):
        mask = y_true == m
        out[int(m)] = float(np.mean(y_pred[mask] == m))
    return out
