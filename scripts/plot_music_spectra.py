"""MUSIC spectra of the DUNES ablation on individual test samples.

The ablation rows of an eta (miscalibration) sweep are all ESPRIT-trained /
ESPRIT-scored. This script re-scores the four virtual-ULA covariances with
MUSIC at evaluation time only (no retraining) and plots their pseudo-spectra on
the same test sample, with the true DoAs marked:

  * DUNES      trained model: X -> SSN -> PC_DUNES -> T
  * PC_DUNES          trained model: X -> sample covariance -> PC_DUNES -> T
  * SS_ESPRIT      classical: X -> sample covariance -> co-array lag averaging
  * SSN_SS_ESPRIT  probe: X -> DUNES's trained SSN -> lag averaging (SSN without PC_DUNES)

All four are (L, L) covariances of the virtual ULA (L = aperture + 1), so MUSIC
runs on the same virtual-array search grid for every method.

Data: dataset files store only the labels; observations are generated per index
from ``dataset_seed`` (src/data_handler.py). The round's test set is therefore
rebuilt in memory from the run's own saved ``config.yaml`` -- no dataset file is
needed. As a check, ESPRIT on the same covariances is
compared against each cell's recorded loss in ``progress.json``.

Sample selection (per round, on the MUSIC errors): ``showcase`` samples where
DUNES's error is at most its median and the best of the other three is
largest above it; ``typical`` samples where every method sits closest to its own
median error. Samples with a true DoA near the search-grid edge are skipped. Selection is per round because each round has its own array
perturbation, test set and trained models.

Outputs (``--out-dir``, default ``<results-dir>/music_spectra_<param><value>``):
  r<k>_<kind>_idx<i>.png/.pdf    one 4-panel figure per selected sample
  r<k>_<kind>_idx<i>.csv         the plotted spectra (angle_deg + one dB column per method), for pgfplots
  all_candidates.pdf             every figure, one per page
  candidates.csv                 per selected sample: true DoAs and per-method MUSIC / ESPRIT errors
  summary.json                   per round: mean MUSIC / ESPRIT RMSPE, recorded loss, win rates

Usage:
    python scripts/plot_music_spectra.py --results-dir outputs/eta_sweep_mra7 \
        --sweep-value 0.5 --rounds 0 1 2
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# Display order (top to bottom), label, and color (reference categorical slots 1-4).
METHODS = ("DUNES", "PC_DUNES", "SS_ESPRIT", "SSN_SS_ESPRIT")
LABELS = {
    "DUNES": "DUNES",
    "PC_DUNES": "PC-DUNES",
    "SS_ESPRIT": "SS-MUSIC",
    "SSN_SS_ESPRIT": "SSN-SS-MUSIC",
}
COLORS = {
    "DUNES": "#2a78d6",
    "PC_DUNES": "#eb6834",
    "SS_ESPRIT": "#1baf7a",
    "SSN_SS_ESPRIT": "#eda100",
}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4e0"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, required=True,
                   help="experiment output dir (holds progress.json, experiment.yaml, runs/)")
    p.add_argument("--sweep-value", type=float, default=0.5)
    p.add_argument("--rounds", type=int, nargs="+", default=[0])
    p.add_argument("--num-showcase", type=int, default=6, help="showcase samples per round")
    p.add_argument("--num-typical", type=int, default=2, help="typical samples per round")
    p.add_argument("--indices", type=int, nargs="+", default=None,
                   help="plot exactly these test-sample indices (per round) instead of selecting")
    p.add_argument("--edge-margin-deg", type=float, default=2.0,
                   help="skip samples with a true DoA this close to the search-grid edge")
    p.add_argument("--max-samples", type=int, default=None,
                   help="only the first N test samples (quick check; disables the recorded-loss check)")
    p.add_argument("--no-title", action="store_true", help="omit the round/sample title (paper version)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", type=Path, default=None)
    return p.parse_args()


def per_sample_rmspe(pred, target):
    """Per-sample RMSPE [rad] with the optimal (Hungarian) pairing, as RMSPELoss."""
    import torch
    from src.metrics.criterions import RMSPELoss

    diff = RMSPELoss.compute_modulo_error(pred.unsqueeze(2), target.unsqueeze(1))
    assign = RMSPELoss.batch_hungarian_assignments(diff ** 2)
    err = torch.gather(diff, 2, assign.unsqueeze(-1)).squeeze(-1)
    return torch.sqrt(torch.mean(err ** 2, dim=1))


def load_round(results_dir: Path, cells: dict, sweep_param: str, sweep_value, rnd: int):
    """Trained DUNES / PC_DUNES of one round (from the local copy of their run dirs),
    the round's system params, and the recorded loss of every ablation row."""
    from src.experiment import ResultsStore, load_source_model

    def cell(name):
        key = ResultsStore.key(sweep_value, name, rnd)
        if key not in cells:
            raise KeyError(f"{key} not in progress.json")
        return cells[key]

    models, saved = {}, {}
    for name in ("DUNES", "PC_DUNES"):
        local = results_dir / "runs" / Path(cell(name)["run_dir"]).name
        models[name], saved[name], ckpt = load_source_model({"run_dir": str(local)}, name, f"r{rnd}")
        print(f"  {name}: {ckpt.relative_to(results_dir)}")
    params = saved["DUNES"].system_model
    if saved["PC_DUNES"].system_model != params:
        raise RuntimeError(f"r{rnd}: DUNES and PC_DUNES runs have different system params")
    if getattr(params, sweep_param) != sweep_value:
        raise RuntimeError(f"r{rnd}: run has {sweep_param}={getattr(params, sweep_param)}, "
                           f"expected {sweep_value}")
    recorded = {m: cell(m)["metrics"]["RMSPELoss"]["loss"] for m in METHODS}
    test_size = int(saved["DUNES"].training.train_test_ratio * saved["DUNES"].training.samples_size)
    return models, params, recorded, test_size


def build_test_set(params, test_size: int):
    """The round's shared test set, rebuilt exactly as ensure_datasets creates it."""
    from src.data_handler import create_dataset
    from src.signal_creation import Samples
    from src.steering_vector_generator import SteeringVectorGenerator

    SteeringVectorGenerator.reset_instance()
    samples_model = Samples(params)
    ds = create_dataset(samples_model, test_size, save_datasets=False, phase="test",
                        dataset_seed=params.dataset_seed, Tmax=params.Tmax)
    ds.materialize(params)
    return ds


def evaluate_round(models, params, ds, n: int, batch_size: int):
    """MUSIC spectra + per-sample MUSIC / ESPRIT errors of the four rows on samples 0..n-1."""
    import torch
    from src.methods_pack.cov_reconstruct import AveragingReconstructor
    from src.methods_pack.esprit import ESPRIT
    from src.methods_pack.music import MUSIC
    from src.utils import device

    dunes, pc_dunes = models["DUNES"], models["PC_DUNES"]
    sys_model = dunes.system_model
    averaging = AveragingReconstructor(sys_model)
    music = MUSIC(sys_model, "angle", use_virtual_array_for_sparse=True).to(device).eval()
    esprit = ESPRIT(sys_model).to(device).eval()
    # ESPRIT exactly as each row was scored: the learned rows through their own
    # test subspace method (complex64 T), the classical rows through ESPRIT(complex128).
    esprit_of = {
        "DUNES": lambda R, M: dunes.pc_dunes.test_subspace_method(R, M)[0],
        "PC_DUNES": lambda R, M: pc_dunes.test_subspace_method(R, M)[0],
        "SS_ESPRIT": lambda R, M: esprit(R, M)[0],
        "SSN_SS_ESPRIT": lambda R, M: esprit(R, M)[0],
    }

    out = {m: {"spectrum": [], "music_pred": [], "music_err": [], "esprit_err": [], "num_peaks": []}
           for m in METHODS}
    truth = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            items = [ds[i] for i in range(start, min(start + batch_size, n))]
            x = torch.stack([it[0] for it in items]).to(device)
            M = int(items[0][1])
            if any(int(it[1]) != M for it in items):
                raise RuntimeError("variable M within a batch is not supported")
            angles = torch.stack([it[2] for it in items]).to(device).to(torch.float64)
            truth.append(angles.cpu().numpy())

            covs = {
                "DUNES": dunes.get_learned_covariance(x, phase="test"),
                "PC_DUNES": pc_dunes.get_learned_covariance(x, phase="test"),
                "SS_ESPRIT": averaging(x),
                "SSN_SS_ESPRIT": averaging.from_covariance(dunes.get_ssn_covariance(x)),
            }
            for m, R in covs.items():
                with warnings.catch_warnings():
                    # "No peaks were found" -> MUSIC falls back to the top grid values;
                    # counted below through num_peaks instead.
                    warnings.simplefilter("ignore")
                    pred, _, _ = music(R, M)
                spec = music.music_spectrum.detach().cpu().numpy()
                out[m]["spectrum"].append(spec.astype(np.float32))
                out[m]["num_peaks"].append(np.array([len(_find_peaks(s)) for s in spec]))
                out[m]["music_pred"].append(pred.detach().cpu().numpy())
                out[m]["music_err"].append(per_sample_rmspe(pred.to(torch.float64), angles).cpu().numpy())
                pred_e = esprit_of[m](R, M).real.to(torch.float64)
                out[m]["esprit_err"].append(per_sample_rmspe(pred_e, angles).cpu().numpy())
            print(f"    {min(start + batch_size, n)}/{n}", end="\r", flush=True)
    print()
    res = {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in out.items()}
    grid_deg = np.rad2deg(music.angels.detach().cpu().numpy())
    return res, np.concatenate(truth), grid_deg


def _find_peaks(s):
    from scipy.signal import find_peaks
    return find_peaks(s)[0]


def select_samples(res, truth, grid_deg, num_showcase: int, num_typical: int, edge_margin_deg: float):
    """[(kind, index)]: showcase = DUNES at or below its median MUSIC error with the
    largest margin to the best other row; typical = every row closest to its own median.
    Samples with a true DoA within ``edge_margin_deg`` of the search-grid edge are skipped:
    MUSIC cannot form a peak there, so their errors say little about the spectra."""
    err = {m: res[m]["music_err"] for m in METHODS}
    e_sd = err["DUNES"]
    true_deg = np.rad2deg(truth)
    inside = np.all((true_deg >= grid_deg[0] + edge_margin_deg)
                    & (true_deg <= grid_deg[-1] - edge_margin_deg), axis=1)
    best_other = np.min([err[m] for m in METHODS if m != "DUNES"], axis=0)
    margin = best_other - e_sd
    eligible = np.flatnonzero(inside & (e_sd <= np.median(e_sd)))
    showcase = eligible[np.argsort(-margin[eligible])][:num_showcase]

    n = len(e_sd)
    pct = {m: np.argsort(np.argsort(err[m])) / max(n - 1, 1) for m in METHODS}
    dev = np.max([np.abs(pct[m] - 0.5) for m in METHODS], axis=0)
    dev[~inside] = np.inf
    typical = [i for i in np.argsort(dev) if i not in set(showcase)][:num_typical]
    return [("showcase", int(i)) for i in showcase] + [("typical", int(i)) for i in typical]


def plot_sample(res, truth, grid_deg, idx: int, title: str):
    import matplotlib.pyplot as plt

    true_deg = np.sort(np.rad2deg(truth[idx]))
    db = {}
    for m in METHODS:
        s = res[m]["spectrum"][idx].astype(np.float64)
        db[m] = 10 * np.log10(s / s.max())
    floor = min(np.floor(min(v.min() for v in db.values()) / 10) * 10, -10)

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9})
    fig, axes = plt.subplots(len(METHODS), 1, figsize=(6.6, 7.2), sharex=True, constrained_layout=True)
    for ax, m in zip(axes, METHODS):
        for t in true_deg:
            ax.axvline(t, color=INK_MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.plot(grid_deg, db[m], color=COLORS[m], lw=1.5, zorder=3)
        est = np.rad2deg(res[m]["music_pred"][idx])
        est_y = np.interp(est, grid_deg, db[m])
        ax.plot(est, est_y, ls="none", marker="o", ms=5, mfc="white", mec=COLORS[m], mew=1.4, zorder=4)
        ax.text(0.008, 0.06, f"{LABELS[m]}   RMSPE {np.rad2deg(res[m]['music_err'][idx]):.2f}°",
                transform=ax.transAxes, ha="left", va="bottom", color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85), zorder=5)
        ax.set_ylim(floor, 3)
        ax.set_xlim(grid_deg[0], grid_deg[-1])
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_MUTED)
        ax.tick_params(colors=INK_MUTED, labelcolor=INK)
    axes[-1].set_xlabel(r"$\theta$ [deg]")
    fig.supylabel("Normalized MUSIC spectrum [dB]", fontsize=9)
    handles = [plt.Line2D([], [], color=INK_MUTED, lw=0.8, ls=(0, (3, 2)), label="True DoA"),
               plt.Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=INK_MUTED, mew=1.4,
                          label="MUSIC estimate")]
    axes[0].legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2,
                   frameon=False, fontsize=8, borderaxespad=0.2)
    if title:
        axes[0].set_title(title, loc="left", color=INK_MUTED, pad=6)
    return fig, db


def main():
    args = parse_args()
    from src.run_utils import resolve_device, set_headless_matplotlib
    set_headless_matplotlib()
    resolve_device(args.device)

    from matplotlib.backends.backend_pdf import PdfPages
    from omegaconf import OmegaConf
    import matplotlib.pyplot as plt

    results_dir = args.results_dir.resolve()
    exp = OmegaConf.load(results_dir / "experiment.yaml")
    sweep_param = exp.sweep.param
    sweep_value = next((v for v in exp.sweep["values"] if float(v) == args.sweep_value), None)
    if sweep_value is None:
        raise ValueError(f"{args.sweep_value} not in the sweep values {list(exp.sweep['values'])}")
    cells = json.loads((results_dir / "progress.json").read_text())["cells"]
    out_dir = args.out_dir or results_dir / f"music_spectra_{sweep_param}{sweep_value}"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary, rows = {}, []
    with PdfPages(out_dir / "all_candidates.pdf") as pdf:
        for rnd in args.rounds:
            print(f"Round {rnd}: loading trained models")
            models, params, recorded, test_size = load_round(results_dir, cells, sweep_param, sweep_value, rnd)
            ds = build_test_set(params, test_size)
            n = min(test_size, args.max_samples or test_size)
            print(f"  evaluating {n}/{test_size} test samples")
            res, truth, grid_deg = evaluate_round(models, params, ds, n, args.batch_size)

            M = truth.shape[1]
            s = {"dataset_seed": params.dataset_seed, "num_samples": n, "M": M, "N": params.N,
                 "array_form": params.array_form, "snr_db": params.snr, "T": params.T, "methods": {}}
            for m in METHODS:
                s["methods"][m] = {
                    "music_rmspe_rad": float(res[m]["music_err"].mean()),
                    "esprit_rmspe_rad": float(res[m]["esprit_err"].mean()),
                    "recorded_esprit_rmspe_rad": recorded[m],
                    "frac_samples_fewer_than_M_peaks": float(np.mean(res[m]["num_peaks"] < M)),
                }
            e_sd = res["DUNES"]["music_err"]
            s["dunes_music_win_rate"] = {
                m: float(np.mean(e_sd < res[m]["music_err"])) for m in METHODS if m != "DUNES"}
            s["dunes_music_win_rate"]["all_three"] = float(np.mean(
                np.all([e_sd < res[m]["music_err"] for m in METHODS if m != "DUNES"], axis=0)))
            summary[f"r{rnd}"] = s

            print(f"  {'method':<15}{'MUSIC':>10}{'ESPRIT':>10}{'recorded':>10}{'<M peaks':>10}   [rad]")
            for m in METHODS:
                d = s["methods"][m]
                print(f"  {m:<15}{d['music_rmspe_rad']:>10.4f}{d['esprit_rmspe_rad']:>10.4f}"
                      f"{d['recorded_esprit_rmspe_rad']:>10.4f}{d['frac_samples_fewer_than_M_peaks']:>10.1%}")
            print(f"  DUNES MUSIC error below: {s['dunes_music_win_rate']}")
            if args.max_samples is None:
                for m in METHODS:
                    d = s["methods"][m]
                    if abs(d["esprit_rmspe_rad"] - d["recorded_esprit_rmspe_rad"]) > 0.02 * d["recorded_esprit_rmspe_rad"]:
                        warnings.warn(f"r{rnd} {m}: ESPRIT {d['esprit_rmspe_rad']:.5f} does not reproduce the "
                                      f"recorded {d['recorded_esprit_rmspe_rad']:.5f} -- wrong data or checkpoint?")

            if args.indices is not None:
                picks = [("sample", i) for i in args.indices]
            else:
                picks = select_samples(res, truth, grid_deg, args.num_showcase,
                                       args.num_typical, args.edge_margin_deg)
            for kind, idx in picks:
                stem = f"r{rnd}_{kind}_idx{idx}"
                title = None if args.no_title else f"{sweep_param} = {sweep_value}, round {rnd}, sample {idx}"
                fig, db = plot_sample(res, truth, grid_deg, idx, title)
                fig.savefig(out_dir / f"{stem}.png", dpi=200)
                fig.savefig(out_dir / f"{stem}.pdf")
                pdf.savefig(fig)
                plt.close(fig)
                with open(out_dir / f"{stem}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["angle_deg"] + [f"{m}_db" for m in METHODS])
                    for k in range(len(grid_deg)):
                        w.writerow([f"{grid_deg[k]:.4f}"] + [f"{db[m][k]:.3f}" for m in METHODS])
                row = {"round": rnd, "kind": kind, "index": idx, "file": stem,
                       "true_doa_deg": " ".join(f"{a:.2f}" for a in np.sort(np.rad2deg(truth[idx])))}
                for m in METHODS:
                    row[f"{m}_music_deg"] = round(float(np.rad2deg(res[m]["music_err"][idx])), 3)
                    row[f"{m}_esprit_deg"] = round(float(np.rad2deg(res[m]["esprit_err"][idx])), 3)
                rows.append(row)
                print(f"  {stem}: MUSIC RMSPE [deg] " + ", ".join(
                    f"{m}={row[f'{m}_music_deg']:.2f}" for m in METHODS))

    with open(out_dir / "candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {len(rows)} figures to {out_dir}")


if __name__ == "__main__":
    main()
