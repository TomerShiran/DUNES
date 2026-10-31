# Imports
import time
import numpy as np
import torch.linalg
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from torch.utils.data.dataloader import DataLoader
from pathlib import Path
from typing import List, Optional, Tuple

# Internal imports
from src.utils import device, validate_constant_sources_number
from src.metrics.criterions import RMSPELoss
from src.methods_pack.music import MUSIC
from src.methods_pack.esprit import ESPRIT
from src.system_model import SystemModel
from src.methods_pack.cov_reconstruct import CovReconstructor, get_cov_reconstruction_method
from src.metrics import crb
from src.eval.reporting import normalize_result
from src.eval.source_enum import compute_confusion_matrix, evaluate_source_enumeration_multi, per_true_m_accuracy, plot_confusion_matrix, summarize_enum_results


def _get_music_from_model(model: nn.Module):
    """Try to extract the MUSIC object from a model's internal subspace method."""
    # DUNES in SSN-only eval mode: uses _ssn_music (MUSIC on physical array)
    if hasattr(model, '_eval_ssn_only') and model._eval_ssn_only:
        if hasattr(model, '_ssn_music') and isinstance(model._ssn_music, MUSIC):
            return model._ssn_music
    # DUNES full pipeline: model.pc_dunes.test_subspace_method
    if hasattr(model, 'pc_dunes') and hasattr(model.pc_dunes, 'test_subspace_method'):
        method = model.pc_dunes.test_subspace_method
        if isinstance(method, MUSIC):
            return method
    # PC_DUNES: model.test_subspace_method
    if hasattr(model, 'test_subspace_method'):
        method = model.test_subspace_method
        if isinstance(method, MUSIC):
            return method
    # SubspaceNet, SubspaceNet_V2, SparseNet: model.diff_method
    if hasattr(model, 'diff_method'):
        method = model.diff_method
        if isinstance(method, MUSIC):
            return method
    return None


def get_model_based_method(method_name: str, system_model: SystemModel):
    """

    Parameters
    ----------
    method_name(str): the method to use - music_1d, music_2d, root_music, esprit...
    system_model(SystemModel) : the system model to use as an argument to the method class.

    Returns
    -------
    an instance of the method.
    """
    if method_name.lower().endswith("music"):
        return MUSIC(system_model=system_model, estimation_parameter="angle")
    if method_name.lower().endswith("esprit"):
        return ESPRIT(system_model)


def evaluate_dnn_model(model: nn.Module, dataset: DataLoader, mode: str = "test",
                       plot_spectrum: bool = False, num_spectrum_plots: int = 1) -> dict:
    """
    Evaluate the DNN model on a given dataset.

    Args:
        model (nn.Module): The trained model to evaluate.
        dataset (DataLoader): The evaluation dataset.
        mode (str): Evaluation mode ("test" or "valid").
        plot_spectrum (bool): If True, plot the MUSIC spectrum from the model's
            internal subspace method on the last batch.

    Returns:
        float: The overall evaluation loss.

    Raises:
        Exception: If the evaluation loss is not implemented for the model type.
    """

    # Initialize values
    overall_loss_angle = 0.0
    overall_accuracy = None
    test_length = 0
    per_m = {}
    last_data = None
    # Set model to eval mode
    model.eval()
    with (torch.no_grad()):
        for data in dataset:
            last_data = data
            if mode == "valid":
                eval_loss = model.validation_step(data)
            else:
                eval_loss = model.test_step(data)

            if isinstance(eval_loss, tuple):
                eval_loss, acc = eval_loss
            else:
                acc = None

            batch_loss = torch.sum(eval_loss).item()
            overall_loss_angle += batch_loss
            if acc is not None:
                if overall_accuracy is None:
                    overall_accuracy = 0.0
                overall_accuracy += acc
            if data[0].dim() == 2:
                batch_len = 1
            else:
                batch_len = data[0].shape[0]
            test_length += batch_len
            # Per-M bookkeeping (batches are M-homogeneous via SameLengthBatchSampler)
            m_key = int(data[1].view(-1)[0])
            bucket = per_m.setdefault(m_key, {"loss": 0.0, "acc": 0.0, "has_acc": False, "count": 0})
            bucket["loss"] += batch_loss
            if acc is not None:
                bucket["acc"] += acc
                bucket["has_acc"] = True
            bucket["count"] += batch_len
            ############################################################################################################
    overall_loss_angle /= test_length
    if overall_accuracy is not None:
        overall_accuracy /= test_length

    # Plot MUSIC spectrum from model's internal subspace method (last batch)
    if plot_spectrum and last_data is not None:
        music_obj = _get_music_from_model(model)
        if music_obj is not None and music_obj.music_spectrum is not None:
            angles = last_data[2].to(device)
            if angles.dim() == 1:
                angles = angles.unsqueeze(0)
            model_name = model._get_name()
            batch_size = music_obj.music_spectrum.shape[0] if music_obj.music_spectrum.dim() > 1 else 1
            for b in range(min(num_spectrum_plots, batch_size)):
                music_obj.plot_spectrum(
                    highlight_corrdinates=angles, batch=b,
                    title=f"{model_name} - MUSIC Spectrum (sample {b})"
                )

    result = normalize_result((overall_loss_angle, overall_accuracy))
    if per_m:
        # Attached AFTER normalize_result (which keeps only loss/Accuracy keys).
        result["per_M"] = {
            m: {"loss": v["loss"] / v["count"],
                "Accuracy": (v["acc"] / v["count"]) if v["has_acc"] else None,
                "count": v["count"]}
            for m, v in sorted(per_m.items())
        }
    return result


def evaluate_model_based(
        dataset: DataLoader,
        system_model: SystemModel,
        criterion: nn.Module,
        algorithm: str,
        cov_recon: CovReconstructor,
        plot_spectrum: bool = False,
        num_spectrum_plots: int = 1):
    """
    Evaluate different model-based algorithms on a given dataset.

    Args:
        dataset (DataLoader): The evaluation dataset.
        system_model (SystemModel): The system model for the algorithms.
        criterion (nn.Module): The loss criterion for evaluation. Defaults to RMSPE.
        algorithm (str): The algorithm to use (e.g., "music", "esprit", "r-music").
        cov_recon (CovReconstructor) : The method to use for the covariance matrix reconstruction
        plot_spectrum (bool): If True and algorithm is MUSIC, plot the spectrum on the last batch.

    Returns:
        overall_loss (Dict): Dict of evaluation loss and accuracy

    Raises:
        Exception: If the algorithm is not supported.
    """
    # Initialize parameters for evaluation
    overall_loss = 0.0
    overall_acc = 0.0
    test_length = 0
    per_m = {}

    model_based = get_model_based_method(algorithm, system_model)
    if isinstance(model_based, nn.Module):
        model_based = model_based.to(device)
        # Set model to eval mode
        model_based.eval()
    # Gradients calculation isn't required for evaluation
    last_angles = None
    with torch.no_grad():
        for i, data in enumerate(dataset):
            x, sources_num, angles = data
            if x.dim() == 2:
                x = x.unsqueeze(0)
            x = x.to(device)
            angles = angles.to(device)
            last_angles = angles
            validate_constant_sources_number(sources_num)
            sources_num = sources_num[0]

            cov = cov_recon(x)
            angles_prediction, source_estimation, _ = model_based(cov, number_of_sources=sources_num)
            batch_loss = criterion(angles_prediction, angles).item()
            overall_loss += batch_loss
            batch_acc = None
            if source_estimation is not None:
                batch_acc = torch.sum(source_estimation == sources_num * torch.ones_like(source_estimation).float()).item()
                overall_acc += batch_acc

            if data[0].dim() == 2:
                batch_len = 1
            else:
                batch_len = data[0].shape[0]
            test_length += batch_len
            # Per-M bookkeeping (batches are M-homogeneous via SameLengthBatchSampler)
            m_key = int(sources_num)
            bucket = per_m.setdefault(m_key, {"loss": 0.0, "acc": 0.0, "has_acc": False, "count": 0})
            bucket["loss"] += batch_loss
            if batch_acc is not None:
                bucket["acc"] += batch_acc
                bucket["has_acc"] = True
            bucket["count"] += batch_len

        overall_loss /= test_length
        overall_acc /= test_length

        # Plot MUSIC spectrum from the last batch
        if plot_spectrum and isinstance(model_based, MUSIC) and model_based.music_spectrum is not None:
            if last_angles is not None and last_angles.dim() == 1:
                last_angles = last_angles.unsqueeze(0)
            batch_size = model_based.music_spectrum.shape[0] if model_based.music_spectrum.dim() > 1 else 1
            for b in range(min(num_spectrum_plots, batch_size)):
                model_based.plot_spectrum(
                    highlight_corrdinates=last_angles, batch=b,
                    title=f"Classical {algorithm.upper()} Spectrum (sample {b})"
                )

        result = normalize_result((overall_loss, overall_acc))
        if per_m:
            result["per_M"] = {
                m: {"loss": v["loss"] / v["count"],
                    "Accuracy": (v["acc"] / v["count"]) if v["has_acc"] else None,
                    "count": v["count"]}
                for m, v in sorted(per_m.items())
            }
        return result


def evaluate_crb(dataset: DataLoader,
                 system_model: SystemModel):
    params = system_model.params
    if isinstance(params.snr, (tuple, list)):
        # Range SNR: each sample draws its own SNR, which the dataset does not keep.
        print("CRB skipped: the SNR is a range (per-sample SNR is not stored)")
        return None
    if system_model.is_sparse_array and params.field_type.lower() == "far":
        crb_sum_1 = 0.0
        test_length = 0
        for i, data in enumerate(dataset):
            x, sources_num, angles = data
            angles = angles.to(device)

            validate_constant_sources_number(sources_num)
            array_pos = torch.from_numpy(system_model.array).to(device=device, dtype=torch.long)

            crb_sncr_exact = crb.calculate_sncr_crb(
                sparse_array=array_pos,
                thetas_rad=angles,  # (B, K)
                snr_db=params.snr,
                L_snapshots=params.T,
                sigma2=params.noise_power,
                return_per_angle=False
            )
            if data[0].dim() == 2:
                test_length += 1
            else:
                test_length += data[0].shape[0]

            crb_sum_1 += torch.sum(crb_sncr_exact)

        crb1 = crb_sum_1 / test_length
        return normalize_result(crb1)

    else:
        print("CRB for this scenario isn't supported yet")
    return


def _rmspe_matched(pred: torch.Tensor, target: torch.Tensor) -> float:
    """RMSPE over the Hungarian-matched min(len(pred), len(target)) pairs.

    Rectangular assignment (scipy) on the modulo-pi squared angular error, so a
    wrong estimated source count is penalized through the enumeration metrics,
    not by breaking the angle metric.
    """
    pred_np = pred.reshape(-1).detach().cpu().numpy()
    target_np = target.reshape(-1).detach().cpu().numpy()
    if pred_np.size == 0 or target_np.size == 0:
        return 0.0
    diff = pred_np[:, None] - target_np[None, :]
    diff = (diff + np.pi / 2) % np.pi - np.pi / 2
    cost = diff ** 2
    row, col = linear_sum_assignment(cost)
    matched = cost[row, col]
    return float(np.sqrt(matched.mean()))


@torch.no_grad()
def evaluate_dnn_model_estimated_M(model: nn.Module, dataset: DataLoader,
                                   system_model: SystemModel, estimator_name: str,
                                   issm_l_eval: int = 2) -> dict:
    """Eval-only DoA estimation using the ESTIMATED number of sources per sample.

    K_hat comes from an enumeration ESPRIT on the model's learned covariance; the
    DoA step then runs per sample with K_hat sources. Never used during training;
    the default (true-M) evaluation path is untouched.
    """
    enum_esprit = ESPRIT(system_model, model_order_estimation=estimator_name,
                         issm_l_eval=issm_l_eval)
    enum_esprit.eval()
    enum_esprit.to(device)
    model.eval()

    overall_loss = 0.0
    overall_correct = 0.0
    test_length = 0
    per_m = {}
    for data in dataset:
        x, sources_num, angles = data
        if x.dim() == 2:
            x = x.unsqueeze(0)
        x = x.to(device)
        angles = angles.to(device)
        if angles.dim() == 1:
            angles = angles.unsqueeze(0)
        sources_num = sources_num.view(-1)

        cov = model.get_learned_covariance(x, phase="test")
        _, _, k_hat, _ = enum_esprit.subspace_separation(cov, number_of_sources=int(sources_num[0]))

        for b in range(cov.shape[0]):
            k_est = int(k_hat[b])
            k_true = int(sources_num[b])
            pred, _, _ = enum_esprit(cov[b:b + 1], number_of_sources=k_est)
            sample_loss = _rmspe_matched(pred[0], angles[b, :k_true])
            overall_loss += sample_loss
            overall_correct += float(k_est == k_true)
            test_length += 1
            bucket = per_m.setdefault(k_true, {"loss": 0.0, "acc": 0.0, "count": 0})
            bucket["loss"] += sample_loss
            bucket["acc"] += float(k_est == k_true)
            bucket["count"] += 1

    result = normalize_result((overall_loss / test_length, overall_correct / test_length))
    result["per_M"] = {
        m: {"loss": v["loss"] / v["count"], "Accuracy": v["acc"] / v["count"],
            "count": v["count"]}
        for m, v in sorted(per_m.items())
    }
    return result


def resolve_enum_estimators(model_order_estimation, issm_l_eval) -> List[Tuple[str, str, int]]:
    """Normalize the evaluation config into a list of (key, moe_name, issm_l) specs.

    `model_order_estimation` may be a single name or a list of names; `issm_l_eval` a
    single L or a list. Every requested L expands the "issm" entry into its own spec
    (keyed `issm_l<L>`); other estimators ignore L and appear once. A single estimator
    with a single L keeps its bare name as the key, so existing result keys and
    confusion-plot filenames are unchanged.
    """
    names = model_order_estimation
    if isinstance(names, str):
        names = [names]
    names = [str(n).lower() for n in names]

    l_values = issm_l_eval
    if not isinstance(l_values, (list, tuple)):
        l_values = [l_values]
    l_values = [int(v) for v in l_values]

    specs: List[Tuple[str, str, int]] = []
    for name in names:
        if name == "issm" and len(l_values) > 1:
            for l in l_values:
                specs.append((f"issm_l{l}", name, l))
        else:
            specs.append((name, name, l_values[0]))
    return specs


def _run_source_enumeration(results, dataset, system_model, eval_models, admm_iterations,
                            cov_recon_method, cov_recon_params, model_order_estimation,
                            issm_l_eval, plots_dir, enum_normalize):
    """Confusion-matrix evaluation of the number-of-sources estimator(s).

    Learned models are enumerated at their trained iteration count(s); the
    classical reconstructor once, at the highest iteration count (reference).
    Every requested estimator scores the SAME reconstructed covariances (one pass per
    source), so estimators are directly comparable. Payloads are JSON-safe and stored
    under results["source_enumeration"]; the per-M eigen-spectra of each reconstruction
    land under results["source_enumeration"]["spectra"].
    """
    specs = resolve_enum_estimators(model_order_estimation, issm_l_eval)
    enum_res = results.setdefault("source_enumeration", {})
    spectra_res = enum_res.setdefault("spectra", {})

    def _run(source, source_name, num_iterations):
        y_true, y_preds, spectra = evaluate_source_enumeration_multi(
            dataset=dataset,
            system_model=system_model,
            estimators=specs,
            source=source,
            phase="test",
        )
        spectra_res[f"{source_name}_iter{num_iterations}"] = spectra
        for key, y_pred in y_preds.items():
            cm_counts, labels = compute_confusion_matrix(y_true, y_pred, normalize=None)
            summ = summarize_enum_results(y_true, y_pred)
            per_m_acc = per_true_m_accuracy(y_true, y_pred)
            enum_res.setdefault(f"iter_{num_iterations}", {})[f"{source_name}_MOE_{key}"] = {
                "summary": summ,
                "labels": labels,
                "confusion_counts": cm_counts.astype(int).tolist(),
                "per_M_accuracy": per_m_acc,
            }
            if plots_dir is not None:
                cm_norm, _ = compute_confusion_matrix(y_true, y_pred, labels=labels,
                                                      normalize=enum_normalize)
                plots_path = Path(plots_dir)
                plots_path.mkdir(parents=True, exist_ok=True)
                plot_confusion_matrix(
                    cm_norm, labels,
                    title=f"{source_name} | iter={num_iterations} | MOE={key.upper()}",
                    normalize=enum_normalize,
                    save_path=plots_path / f"confusion_{source_name}_{key}_iter{num_iterations}.png",
                )

    # Learned models: enumerate at their trained iteration count(s) only.
    for eval_model in eval_models:
        for num_iterations in (admm_iterations or []):
            if num_iterations <= eval_model.get_max_iterations():
                eval_model.set_num_test_iterations(num_iterations)
                _run(eval_model, eval_model._get_name(), num_iterations)

    # Classical reference: one extra pass at the highest iteration count.
    if admm_iterations:
        n_ref = max(admm_iterations)
        params = dict(cov_recon_params or {})
        params['max_iter'] = n_ref
        cov_recon = get_cov_reconstruction_method(cov_recon_method, system_model, **params)
        _run(cov_recon, cov_recon.__class__.__name__, n_ref)


def _print_enum_report(results: dict):
    """Print per-M RMSPE/accuracy tables and source-enumeration summaries."""
    for crit_name, methods in results.items():
        if crit_name == "source_enumeration" or not isinstance(methods, dict):
            continue
        for method, res in methods.items():
            per_m = res.get("per_M") if isinstance(res, dict) else None
            if not per_m:
                continue
            print(f"\n--- {crit_name} | {method} | per-M breakdown ---")
            print(f"{'M':>4} {'count':>8} {'loss':>12} {'enum acc':>10}")
            for m in sorted(per_m):
                row = per_m[m]
                acc = row.get("Accuracy")
                acc_str = f"{acc:>10.4f}" if acc is not None else f"{'n/a':>10}"
                print(f"{m:>4} {row['count']:>8} {row['loss']:>12.6f} {acc_str}")
            total_count = sum(r["count"] for r in per_m.values())
            overall_acc = res.get("Accuracy")
            overall_acc_str = (f"{overall_acc:>10.4f}" if overall_acc is not None
                               else f"{'n/a':>10}")
            print(f"{'all':>4} {total_count:>8} {res.get('loss'):>12.6f} {overall_acc_str}")

    enum = results.get("source_enumeration") or {}
    for iter_key, entries in enum.items():
        if iter_key == "spectra":  # diagnostic payload, not per-estimator results
            continue
        for name, payload in entries.items():
            summ = payload.get("summary", {})
            print(f"\n--- Source enumeration | {iter_key} | {name} | "
                  f"acc={summ.get('acc', 0.0):.4f} (N={summ.get('N', 0)}) ---")
            per_m_acc = payload.get("per_M_accuracy", {})
            if per_m_acc:
                print(f"{'M':>4} {'acc':>8}")
                for m in sorted(per_m_acc):
                    print(f"{m:>4} {per_m_acc[m]:>8.4f}")


def evaluate(
        generic_test_dataset: DataLoader,
        criterions: List[nn.Module],
        system_model: SystemModel,
        subspace_methods: list = None,
        model_tmp: nn.Module = None,
        cov_recon_method='sample',
        cov_recon_params: dict = None,
        admm_iterations: list = None,
        eval_ssn_only: bool = False,
        plot_results: bool = False,
        num_spectrum_plots: int = 1,
        model_order_estimation: str = None,
        issm_l_eval: int = 2,
        use_estimated_M: bool = False,
        plots_dir=None):
    if cov_recon_method == 'admm':
        results = admm_evaluation(generic_test_dataset, criterions, system_model, model_tmp, subspace_methods,
                                  cov_recon_method, cov_recon_params, admm_iterations,
                                  model_order_estimation=model_order_estimation, issm_l_eval=issm_l_eval,
                                  use_estimated_M=use_estimated_M, plots_dir=plots_dir)

    else:
        # Set SSN-only evaluation mode if requested (for DUNES models)
        # Only relevant when working in the physical domain (not ADMM/virtual)
        if eval_ssn_only and model_tmp is not None and hasattr(model_tmp, 'set_eval_mode'):
            model_tmp.set_eval_mode(ssn_only=True)
            print("Evaluation mode: SSN-only (MUSIC on physical array)")

        results = {}
        for crit in criterions:
            crit_name = crit.__class__.__name__
            # initialize per-criterion dict
            res = results.setdefault(crit_name, {})

            has_music = subspace_methods and any(m.lower() == 'music' or m.lower() == '1d-music' for m in subspace_methods)
            if model_tmp is not None:
                model_tmp.set_test_criteria(crit)
                model_test_loss = evaluate_dnn_model(
                    model_tmp, generic_test_dataset,
                    plot_spectrum=plot_results and has_music,
                    num_spectrum_plots=num_spectrum_plots)
                model_name = model_tmp._get_name()
                if eval_ssn_only:
                    model_name += "_SSN_only"
                res[model_name] = model_test_loss
            # Evaluate classical subspace methods
            cov_recon = get_cov_reconstruction_method(cov_recon_method, system_model, **cov_recon_params)
            for algorithm in subspace_methods:
                start = time.time()
                plot_this = plot_results and (algorithm.lower() == 'music' or algorithm.lower() == '1d-music')
                loss = evaluate_model_based(
                    generic_test_dataset,
                    system_model,
                    criterion=crit,
                    algorithm=algorithm,
                    cov_recon=cov_recon,
                    plot_spectrum=plot_this,
                    num_spectrum_plots=num_spectrum_plots)
                if system_model.params.signal_nature == "coherent" and algorithm.lower() in ["1d-music", "2d-music",
                                                                                             "r-music", "esprit", "music"]:
                    algorithm += "(SPS)"
                print(f"{algorithm} evaluation time: {time.time() - start}")
                res[algorithm] = loss

    crb_result = evaluate_crb(generic_test_dataset, system_model)
    if crb_result is not None:
        results[criterions[0].__class__.__name__]['crb_sncr'] = crb_result

    for crit_name, method_dict in results.items():
        print(f"\n=== Results for {crit_name} ===")
        for method, loss in method_dict.items():
            print(f"{method} = {loss}")

    return results


def admm_evaluation(generic_test_dataset: DataLoader,
                    criterions: List[nn.Module],
                    system_model: SystemModel,
                    model: nn.Module = None,
                    subspace_methods: list = None,
                    cov_recon_method='admm',
                    cov_recon_params: dict = None,
                    admm_iterations: list = None,
                    model_order_estimation: str = None,
                    issm_l_eval: int = 2,
                    use_estimated_M: bool = False,
                    plots_dir=None,
                    enum_normalize: Optional[str] = "true"):
    results = {}
    eval_models = [model] if model is not None else []

    if admm_iterations is None:
        admm_iterations = [model.num_iter]
    for crit in criterions:
        crit_name = crit.__class__.__name__
        # initialize per-criterion dict
        res = results.setdefault(crit_name, {})
        print(f"\n=== Evaluating criterion {crit_name} ===")

        for eval_model in eval_models:
            eval_model.set_test_criteria(crit)

        for num_iterations in admm_iterations:
            print(f"\n=== Evaluating {num_iterations} Iterations ===")

            for eval_model in eval_models:
                if num_iterations <= eval_model.get_max_iterations():
                    # Evaluate DNN models if given
                    eval_model.set_num_test_iterations(num_iterations)
                    for subspace_method in subspace_methods:
                        eval_model.set_test_subspace_method(
                            subspace_method)  # TODO: Make it in a more robust and configurable way
                        model_test_loss = evaluate_dnn_model(eval_model, generic_test_dataset)
                        model_name = eval_model._get_name()
                        res[f"{model_name}_{eval_model.get_max_iterations()}_{subspace_method}_{num_iterations}"] = model_test_loss

                    if (use_estimated_M and model_order_estimation is not None
                            and isinstance(crit, RMSPELoss)):
                        # Optional: DoA estimation with the ESTIMATED number of sources.
                        # With several estimators configured, the FIRST one drives this.
                        _, primary_moe, primary_l = resolve_enum_estimators(
                            model_order_estimation, issm_l_eval)[0]
                        est_result = evaluate_dnn_model_estimated_M(
                            eval_model, generic_test_dataset, system_model,
                            primary_moe, issm_l_eval=primary_l)
                        res[f"{model_name}_{eval_model.get_max_iterations()}_esprit_{num_iterations}_estM"] = est_result


            # Evaluate classical methods:
            cov_recon_params['max_iter'] = num_iterations
            cov_recon = get_cov_reconstruction_method(cov_recon_method, system_model, **cov_recon_params)
            cov_name = cov_recon.__class__.__name__
            for algorithm in subspace_methods:
                loss = evaluate_model_based(
                    generic_test_dataset,
                    system_model,
                    criterion=crit,
                    algorithm=algorithm,
                    cov_recon=cov_recon)
                if system_model.params.signal_nature == "coherent" and algorithm.lower() in ["1d-music", "2d-music",
                                                                                             "r-music", "esprit"]:
                    algorithm += "(SPS)"
                res[f"{cov_name}_{algorithm}_{num_iterations}"] = loss

    if model_order_estimation is not None:
        _run_source_enumeration(results, generic_test_dataset, system_model, eval_models,
                                admm_iterations, cov_recon_method, cov_recon_params,
                                model_order_estimation, issm_l_eval, plots_dir, enum_normalize)

    _print_enum_report(results)
    return results
