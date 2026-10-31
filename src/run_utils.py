"""Shared helpers for running DUNES as non-interactive jobs.

This module centralises the boilerplate needed to turn an interactive script
into a fire-and-forget batch job:

* command-line argument parsing (``--config``, ``--output-dir``, ``--seed``,
  ``--device``, ``--pretrained``, ``--start-phase``, ``--run-name``);
* creation of a unique per-run output directory;
* logging to both the console and a file inside the run directory;
* an environment/debug banner (Python, PyTorch, CUDA, GPU);
* device resolution that cooperates with ``src/utils.device`` via the
  ``DUNES_DEVICE`` environment variable;
* saving the resolved config and the run metrics into the run directory.

``main.py`` and ``run_experiment.py`` both use these.

IMPORTANT: ``set_headless_matplotlib()`` and ``resolve_device()`` must be
called *before* importing modules that bind matplotlib's backend or
``src.utils.device`` (i.e. before importing ``SimulationRunner``).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

__all__ = [
    "build_arg_parser",
    "set_headless_matplotlib",
    "resolve_device",
    "make_run_dir",
    "setup_logging",
    "log_environment",
    "save_config",
    "save_metrics",
    "save_plot",
    "apply_smoke_overrides",
    "DATASETS_PATH",
]

# Shared dataset root: dataset files are reused across runs and experiments
# (keyed by physical params + size), never stored per run.
DATASETS_PATH = Path(__file__).resolve().parents[1] / "data" / "datasets" / "uniform_bias_spacing"


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the standard DUNES command-line interface."""
    parser = argparse.ArgumentParser(
        description="Run a DUNES simulation as a non-interactive job.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the YAML configuration file (e.g. src/config/PC_DUNES.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Base directory under which a unique per-run directory is created.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Process seed. Default: a random seed (logged and saved to <run dir>/seed.txt).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Compute device: auto | cpu | cuda | cuda:0 ...",
    )
    parser.add_argument(
        "--pretrained",
        default=None,
        help="Path to a pretrained checkpoint to resume from (optional).",
    )
    parser.add_argument(
        "--start-phase",
        type=int,
        default=0,
        help="Phase index to start from for multi-phase training (0-indexed).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional label appended to the run directory name.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Tiny end-to-end run (500 samples, 2 epochs per phase) to check the pipeline.",
    )
    return parser


def apply_smoke_overrides(cfg) -> None:
    """Shrink a SimulationConfig to a tiny end-to-end pipeline check (in place)."""
    cfg.training.samples_size = 500
    cfg.training.epochs = 2
    if cfg.training.training_phases:
        for phase in cfg.training.training_phases:
            phase["epochs"] = 2


def set_headless_matplotlib() -> None:
    """Force a non-interactive matplotlib backend (safe on headless nodes).

    Must run before any ``matplotlib.pyplot`` import elsewhere in the process.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)


def resolve_device(arg: str) -> str:
    """Resolve the requested device and publish it via ``DUNES_DEVICE``.

    Sets the ``DUNES_DEVICE`` environment variable so the module-level
    ``device`` in :mod:`src.utils` (read at import time) picks up the override.
    Call this *before* importing ``SimulationRunner`` / ``src.utils``.

    Returns the resolved device string for logging.
    """
    requested = (arg or "auto").strip().lower()
    os.environ["DUNES_DEVICE"] = requested
    # Import lazily so the env var above is in place first.
    import torch

    if requested in ("", "auto"):
        resolved = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif requested == "cuda":
        resolved = "cuda:0"
    else:
        resolved = requested
    return resolved


def make_run_dir(base: str | os.PathLike, run_name: str | None = None) -> Path:
    """Create and return a unique per-run output directory.

    Layout::

        <base>/<date>_<time>_local[_<run-name>]/
            checkpoints/  plots/  metrics/  logs/

    The fixed ``local`` token keeps the three-token prefix that
    ``src.experiment._run_dir_key`` strips (``--recover`` relies on it).
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [timestamp, "local"]
    if run_name:
        parts.append(str(run_name))
    run_dir = Path(base) / "_".join(parts)
    for sub in ("checkpoints", "plots", "metrics", "logs"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    return run_dir


def setup_logging(run_dir: Path, level: int = logging.INFO) -> logging.Logger:
    """Configure root logging to both stdout and ``<run_dir>/logs/run.log``."""
    log_file = Path(run_dir) / "logs" / "run.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)
    # Avoid duplicate handlers if called more than once in the same process.
    for handler in list(root.handlers):
        root.removeHandler(handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    root.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    return root


def log_environment(logger: logging.Logger, device: str | None = None) -> None:
    """Log Python/PyTorch/CUDA/GPU details useful for debugging runs."""
    import torch

    logger.info("===== Environment =====")
    logger.info("Python: %s", platform.python_version())
    logger.info("Platform: %s", platform.platform())
    logger.info("PyTorch: %s", torch.__version__)
    cuda_available = torch.cuda.is_available()
    logger.info("CUDA available: %s", cuda_available)
    if cuda_available:
        try:
            logger.info("GPU: %s", torch.cuda.get_device_name(0))
        except Exception as exc:  # pragma: no cover - defensive
            logger.info("GPU: <unavailable: %s>", exc)
    try:
        import numpy as np

        logger.info("NumPy: %s", np.__version__)
    except Exception:  # pragma: no cover
        pass
    if device is not None:
        logger.info("Resolved device: %s", device)
    logger.info("CWD: %s", os.getcwd())
    logger.info("CUDA_VISIBLE_DEVICES: %s", os.getenv("CUDA_VISIBLE_DEVICES", "<none>"))
    logger.info("=======================")


def save_config(cfg, run_dir: Path) -> Path:
    """Save the resolved config into the run directory as ``config.yaml``."""
    from omegaconf import OmegaConf

    out_path = Path(run_dir) / "config.yaml"
    # cfg may be a structured dataclass object or an OmegaConf container.
    container = OmegaConf.structured(cfg) if not OmegaConf.is_config(cfg) else cfg
    OmegaConf.save(container, out_path)
    return out_path


def _flatten(d, parent_key=""):
    """Flatten a nested dict into ``{"a/b/c": value}`` rows for CSV export."""
    rows = {}
    if isinstance(d, dict):
        for key, value in d.items():
            new_key = f"{parent_key}/{key}" if parent_key else str(key)
            rows.update(_flatten(value, new_key))
    else:
        rows[parent_key] = d
    return rows


def save_metrics(metrics, run_dir: Path) -> None:
    """Save metrics to ``metrics/results.json`` and a flat ``results.csv``."""
    if metrics is None:
        logging.getLogger(__name__).warning("No metrics returned; skipping save.")
        return

    metrics_dir = Path(run_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    json_path = metrics_dir / "results.json"
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    if isinstance(metrics, dict):
        flat = _flatten(metrics)
        csv_path = metrics_dir / "results.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            for key, value in flat.items():
                writer.writerow([key, value])


def save_plot(fig, model, base_path, plot_type="Loss", suffix=""):
    """
    Save a matplotlib figure with standardized naming and path structure.

    Args:
        fig: matplotlib Figure object
        model: Model object (needs get_model_name() method)
        base_path: Base path (typically self.paths["saving"])
        plot_type: Type of plot (e.g., "Loss", "Accuracy") for filename prefix
        suffix: Optional suffix for filename (e.g., "_phase1", "_ssn_only")
    """
    dt_string_for_save = datetime.now().strftime("%d_%m_%Y_%H_%M")
    figures_saving_path = base_path.parent / "simulations" / "results" / "plots"
    figures_saving_path.mkdir(parents=True, exist_ok=True)
    filename = f"{plot_type}_{model.get_model_name()}{suffix}_{dt_string_for_save}.png"
    fig.savefig(figures_saving_path / filename)
