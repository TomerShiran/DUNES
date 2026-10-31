"""Unified experiment runner core.

Drives one experiment (see ``src/config/experiment_config.py``): for each
round x sweep value it first materializes the shared dataset once (an explicit
first-class step -- no "run model X first so its dataset gets reused" ordering
convention), then trains/evaluates every learned method through the unchanged
:class:`SimulationRunner`, evaluates standalone baselines on the same test
set, evaluates probes (a classical completion on an intermediate covariance of
a learned method's trained checkpoint), harvests free baselines from learned
methods' results, and aggregates everything into one canonical results table.

State lives in ``<output-dir>/<experiment-name>/progress.json`` (atomic
writes); completed (sweep value, method, round) cells are skipped on rerun, so
an interrupted experiment resumes where it stopped.

Heavy imports (torch, SimulationRunner) are deferred to function bodies so the
CLI can resolve the device via ``DUNES_DEVICE`` first (see src/run_utils.py).
"""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import os
import socket
import time
import uuid
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from omegaconf import DictConfig, OmegaConf

from src.config.experiment_config import (ExperimentConfig, MethodSpec, build_run_config,
                                          resolve_pretrained)
from src.config.simulation_config import SimulationConfig, SystemModelParams
from src.run_utils import DATASETS_PATH, apply_smoke_overrides, make_run_dir, save_config, save_metrics

# Each learned run dir records the process seed it trained with (the seed is
# random per job unless --seed is given, so it cannot be re-derived later).
RUN_SEED_FILE = "seed.txt"

logger = logging.getLogger(__name__)


def experiment_dir(output_dir, exp: ExperimentConfig, smoke_test: bool = False) -> Path:
    """Stable, name-keyed directory so progress.json survives across reruns."""
    name = exp.name + ("_smoke" if smoke_test else "")
    return Path(output_dir) / name


# ---------------------------------------------------------------------------
# Result extraction (fail loud -- never a silent None)
# ---------------------------------------------------------------------------

def extract_metrics(result: dict, result_key: Optional[str] = None,
                    model_type: Optional[str] = None, label: str = "") -> Dict[str, dict]:
    """Extract ``{criterion: {"loss", "Accuracy"}}`` for one method.

    ``result`` is the nested dict returned by ``evaluate()``:
    ``{criterion_class_name: {method_key: {"loss", "Accuracy"}}}``.
    With ``result_key`` the key is looked up verbatim (missing under a given
    criterion is tolerated -- e.g. ``crb_sncr`` only exists under the first
    criterion -- but it must exist under at least one). Without it, the unique
    key equal to or prefixed by ``model_type`` is used and any ambiguity or
    miss raises with the available keys listed.
    """
    metrics: Dict[str, dict] = {}
    for crit_name, crit_dict in result.items():
        if crit_name == "source_enumeration" or not isinstance(crit_dict, dict):
            continue
        if result_key is not None:
            if result_key in crit_dict:
                metrics[crit_name] = crit_dict[result_key]
            continue
        candidates = [k for k in crit_dict
                      if (k == model_type or k.startswith(f"{model_type}_"))
                      and not k.endswith("_estM")]  # estimated-M keys are auxiliary
        if len(candidates) != 1:
            raise KeyError(
                f"{label}: expected exactly one result key for model type "
                f"'{model_type}' under criterion '{crit_name}', found {candidates}. "
                f"Available keys: {sorted(crit_dict)}. Set 'result_key' explicitly.")
        metrics[crit_name] = crit_dict[candidates[0]]

    if not metrics:
        available = {c: sorted(d) for c, d in result.items()
                     if isinstance(d, dict) and c != "source_enumeration"}
        raise KeyError(f"{label}: result key '{result_key}' not found under any "
                       f"criterion. Available keys per criterion: {available}")
    return metrics


# ---------------------------------------------------------------------------
# Resumable results store (one progress.json per experiment, atomic writes)
# ---------------------------------------------------------------------------

class ResultsStore:
    """Persistent (sweep value, method, round) -> result cells.

    Each cell keeps the per-criterion extracted metrics (the canonical values
    the summary is built from) plus, for learned methods, the full raw
    ``evaluate()`` dict so harvest methods can extract from it -- including
    from a previous process after a crash/resume.

    Safe for concurrent writers (parallel runs of one experiment -- split by sweep
    value and/or by method -- all targeting the same progress.json):

    * there is no in-memory cache; every read hits disk;
    * a write goes to a temp file whose name is unique to the writer and is
      then renamed into place, so readers only ever see a complete file. (A
      temp name shared by all writers let one job truncate the file another
      job was about to rename into place: an empty progress.json, and
      ``JSONDecodeError: Expecting value ... (char 0)`` in every reader.)
    * ``record()`` holds a cross-process lock around its read-merge-write
      (``progress.lock``, created with O_EXCL, which is atomic on local and
      network file systems alike), so two jobs recording at the same moment
      cannot drop each other's cell. A lock left behind by a job killed inside
      that window (milliseconds) is taken over after ``LOCK_STALE_S``.

    Should a learned cell ever go missing regardless, :func:`recover_cells`
    rebuilds it from its run directory (``--recover``).
    """

    LOCK_STALE_S = 120.0   # generous: compute-node clocks vs. the file server's
    READ_RETRIES = 8

    def __init__(self, path):
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(".lock")
        if self.path.exists():
            logger.info("Resuming: %d completed cells found in %s",
                        len(self._read().get("cells", {})), self.path)

    def _read(self) -> dict:
        if not self.path.exists():
            return {"cells": {}}
        last_err: Optional[Exception] = None
        for attempt in range(self.READ_RETRIES):
            try:
                with open(self.path) as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                # Writes are atomic renames, so a bad read is either a transient
                # view on a network file system mid-update (retry) or a file left
                # broken by an older version of this store (fails below).
                last_err = e
                time.sleep(0.25 * (attempt + 1))
        raise RuntimeError(
            f"{self.path} could not be read as JSON ({last_err}). If it is empty or "
            f"truncated, `run_experiment.py --experiment ... --recover` moves it aside and "
            f"rebuilds the learned cells from {self.path.parent / 'runs'}; classical rows "
            f"are recomputed by the next run.") from last_err

    @classmethod
    def quarantine_if_corrupt(cls, path) -> Optional[Path]:
        """If ``path`` exists but is not valid JSON, move it aside (returning the
        backup path) so a fresh store can be rebuilt with :func:`recover_cells`."""
        path = Path(path)
        if not path.exists():
            return None
        try:
            with open(path) as f:
                json.load(f)
            return None
        except (json.JSONDecodeError, OSError):
            backup = path.with_name(f"progress_corrupt_{datetime.now():%Y%m%d_%H%M%S}.json.bak")
            path.replace(backup)
            return backup

    def _write(self, data: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2, default=str)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)  # atomic on the same filesystem
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    @contextlib.contextmanager
    def _locked(self):
        """Exclusive cross-process section: an O_EXCL lock file next to the store."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            try:
                fd = os.open(self.lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                break
            except FileExistsError:
                pass
            try:
                st = self.lock_path.stat()
            except FileNotFoundError:
                continue  # released between our attempt and the stat
            if time.time() - st.st_mtime > self.LOCK_STALE_S:
                # Left by a process killed while holding it. Re-check that it is
                # still that file before removing it (a new holder may have replaced it).
                try:
                    if self.lock_path.stat().st_mtime_ns == st.st_mtime_ns:
                        self.lock_path.unlink()
                        logger.warning("Removed stale %s (%.0f s old)",
                                       self.lock_path, time.time() - st.st_mtime)
                except FileNotFoundError:
                    pass
                continue
            time.sleep(0.05)
        try:
            with os.fdopen(fd, "w") as f:
                f.write(f"{socket.gethostname()} pid={os.getpid()} "
                        f"{datetime.now():%Y-%m-%dT%H:%M:%S}\n")
            yield
        finally:
            self.lock_path.unlink(missing_ok=True)

    @staticmethod
    def key(sweep_value, method_name: str, rnd: int) -> str:
        sv = "single" if sweep_value is None else str(sweep_value)
        return f"{sv}::{method_name}::r{rnd}"

    def is_done(self, sweep_value, method_name: str, rnd: int) -> bool:
        return self.key(sweep_value, method_name, rnd) in self._read()["cells"]

    def get(self, sweep_value, method_name: str, rnd: int) -> Optional[dict]:
        return self._read()["cells"].get(self.key(sweep_value, method_name, rnd))

    def cells(self) -> Dict[str, dict]:
        return self._read()["cells"]

    def record(self, sweep_value, method_name: str, rnd: int, metrics: Dict[str, dict],
               result: Optional[dict] = None, run_dir=None, seed: Optional[int] = None,
               harvested_from: Optional[str] = None, samples_size: Optional[int] = None,
               snr=None, train_time_s: Optional[float] = None,
               eval_time_s: Optional[float] = None, optimizer_steps: Optional[int] = None,
               completed_epochs: Optional[int] = None, best_epoch: Optional[int] = None,
               config_path=None, checkpoint_path=None, status: Optional[str] = None,
               skipped_steps: Optional[int] = None, phases: Optional[List[dict]] = None,
               pretrained: Optional[str] = None):
        cell = {
            "sweep_value": sweep_value,
            "method": method_name,
            "round": rnd,
            "metrics": metrics,
            "result": result,
            "run_dir": str(run_dir) if run_dir is not None else None,
            "seed": seed,
            "harvested_from": harvested_from,
            # Optional telemetry (None for baselines/harvests and older cells).
            "samples_size": samples_size,
            "snr": snr,
            "train_time_s": train_time_s,
            "eval_time_s": eval_time_s,
            "optimizer_steps": optimizer_steps,
            "skipped_steps": skipped_steps,     # batches whose backward() failed
            "completed_epochs": completed_epochs,
            "best_epoch": best_epoch,
            "phases": phases,                   # per-phase telemetry (multi-phase runs)
            "pretrained": pretrained,           # resolved warm-start checkpoint, if any
            "config_path": str(config_path) if config_path is not None else None,
            "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
            "status": status,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        with self._locked():
            data = self._read()  # merge into whatever other processes saved meanwhile
            data["cells"][self.key(sweep_value, method_name, rnd)] = cell
            self._write(data)

    @staticmethod
    def _accuracy_of(m: dict):
        """Enumeration accuracy, or None when the method reports none.

        `normalize_result` substitutes 0.0 for a missing accuracy, so a bare 0 is
        ambiguous. Methods without a model-order estimator (classical reconstructors,
        CRB harvests) also have no per-M Accuracy -- that is the discriminator.
        """
        acc = (m or {}).get("Accuracy")
        if acc:
            return acc
        per_m = (m or {}).get("per_M") or {}
        if any((v or {}).get("Accuracy") is not None for v in per_m.values()):
            return acc  # genuinely measured, and genuinely 0
        return None

    def rows(self):
        """Canonical long-form records for aggregation."""
        for cell in self._read()["cells"].values():
            for crit, m in (cell.get("metrics") or {}).items():
                yield {
                    "sweep_value": cell["sweep_value"],
                    "method": cell["method"],
                    "round": cell["round"],
                    "seed": cell.get("seed"),
                    "samples_size": cell.get("samples_size"),
                    "snr": cell.get("snr"),
                    "criterion": crit,
                    "loss": (m or {}).get("loss"),
                    "accuracy": self._accuracy_of(m),
                    "train_time_s": cell.get("train_time_s"),
                    "eval_time_s": cell.get("eval_time_s"),
                    "optimizer_steps": cell.get("optimizer_steps"),
                    "skipped_steps": cell.get("skipped_steps"),
                    "completed_epochs": cell.get("completed_epochs"),
                    "best_epoch": cell.get("best_epoch"),
                    "status": cell.get("status"),
                }


# ---------------------------------------------------------------------------
# Dataset creation (explicit first-class step, shared across all methods)
# ---------------------------------------------------------------------------

def ensure_datasets(work: List[tuple]):
    """Create every missing dataset file for the given ``(run_cfg, phases)`` pairs.

    Replaces the old "run PC_DUNES first so it creates the dataset the others
    load" ordering convention. Files are keyed by physical params + size
    (``set_dataset_filename``), so all methods at a sweep point share them;
    generation is deterministic via ``dataset_seed`` regardless of process
    seed.
    """
    from src.data_handler import create_dataset, set_dataset_filename
    from src.signal_creation import Samples
    from src.steering_vector_generator import SteeringVectorGenerator

    needed: Dict[tuple, tuple] = {}
    for cfg, phases in work:
        test_size = int(cfg.training.train_test_ratio * cfg.training.samples_size)
        specs = []
        if "train" in phases:
            specs.append(("train", cfg.training.samples_size, cfg.system_model))
        if "test" in phases:
            specs.append(("test", test_size, cfg.system_model))
        for phase, size, params in specs:
            filename = "Generic_DataSet" + set_dataset_filename(params, size)
            needed[(phase, filename)] = (phase, size, params)

    for (phase, filename), (_, size, params) in needed.items():
        target = DATASETS_PATH / phase / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            logger.info("Dataset exists (%s): %s", phase, filename)
            continue
        logger.info("Creating dataset (%s, %d samples): %s", phase, size, filename)
        # New system-model params (e.g. a new eta) must actually reach the
        # steering-vector singleton.
        SteeringVectorGenerator.reset_instance()
        samples_model = Samples(params)
        create_dataset(samples_model, size, save_datasets=True,
                       datasets_path=DATASETS_PATH, phase=phase,
                       dataset_seed=params.dataset_seed, Tmax=params.Tmax)
    SteeringVectorGenerator.reset_instance()


# ---------------------------------------------------------------------------
# Standalone baseline evaluation (classical method, no training)
# ---------------------------------------------------------------------------

def _shared_test_loader(run_cfg: SimulationConfig):
    """The shared test set of one (sweep value, round), batched exactly like
    ``SimulationRunner.evaluate_model`` does for the learned methods."""
    import torch

    from src.data_handler import (SameLengthBatchSampler, apply_max_m_filter, collate_fn,
                                  load_datasets)

    test_size = int(run_cfg.training.train_test_ratio * run_cfg.training.samples_size)
    test_dataset = load_datasets(run_cfg.system_model, test_size, DATASETS_PATH,
                                 is_training=False)
    test_dataset = apply_max_m_filter(test_dataset, run_cfg.training.max_M)
    test_dataset.clear_materialization()
    test_dataset.materialize(run_cfg.system_model)
    return torch.utils.data.DataLoader(
        test_dataset,
        collate_fn=collate_fn,
        batch_sampler=SameLengthBatchSampler(test_dataset, batch_size=128),
        shuffle=False,
        pin_memory=True,
    )


def _evaluate_classical(run_cfg: SimulationConfig, system_model, cov_recon,
                        algorithm: str) -> Dict[str, dict]:
    """Reconstruct every test batch with ``cov_recon`` and run ``algorithm`` on
    the result, once per configured criterion."""
    from src.evaluation import evaluate_model_based
    from src.metrics.criterions import set_criterions

    test_loader = _shared_test_loader(run_cfg)
    criterions = set_criterions(run_cfg.evaluation.criterion, system_model.array)
    metrics: Dict[str, dict] = {}
    for crit in criterions:
        metrics[crit.__class__.__name__] = evaluate_model_based(
            test_loader, system_model, criterion=crit,
            algorithm=algorithm, cov_recon=cov_recon)
    return metrics


def evaluate_baseline(method: MethodSpec, run_cfg: SimulationConfig) -> Dict[str, dict]:
    """Evaluate a classical baseline on the shared test set.

    Same DataLoader/criterion path as ``SimulationRunner.evaluate_model``, but
    with no learned model: reconstruct the covariance with the method's
    reconstructor and run the subspace algorithm on it.
    """
    from src.methods_pack.cov_reconstruct import get_cov_reconstruction_method
    from src.steering_vector_generator import SteeringVectorGenerator
    from src.system_model import SystemModel

    SteeringVectorGenerator.reset_instance()
    system_model = SystemModel(run_cfg.system_model)

    # Constructor kwargs differ per reconstructor (e.g. ADMMReconstructorCVXPY
    # only accepts mu) -- pass only what each one understands, then let the
    # method's explicit cov_recon_params win.
    recon_kwargs: Dict[str, Any] = {}
    if method.covariance_reconstruction == "admm":
        recon_kwargs.update(asdict(run_cfg.admm_params))
    elif method.covariance_reconstruction == "admm_cvxpy":
        recon_kwargs["mu"] = run_cfg.admm_params.mu
    recon_kwargs.update(method.cov_recon_params or {})
    cov_recon = get_cov_reconstruction_method(
        method.covariance_reconstruction, system_model, **recon_kwargs)

    metrics = _evaluate_classical(run_cfg, system_model, cov_recon, method.algorithm)

    # Reconstructors that track solver health (e.g. SPA) report it once per cell.
    base_recon = getattr(cov_recon, "base_reconstructor", cov_recon)
    if hasattr(base_recon, "summary"):
        logger.info("%s: %s", method.name, base_recon.summary())

    SteeringVectorGenerator.reset_instance()
    return metrics


# ---------------------------------------------------------------------------
# Probe evaluation (classical completion on a trained model's intermediate covariance)
# ---------------------------------------------------------------------------

# probe_stage -> (model, x) -> (B,N,N) physical-array covariance. Reads the
# trained model only; no model class is modified for this.
PROBE_STAGE_COVARIANCE = {
    # The surrogate covariance DUNES hands to PC_DUNES
    # (DUNES.get_ssn_covariance).
    "ssn": lambda model, x: model.get_ssn_covariance(x),
}
# probe_stage -> the source's training modes that train that stage; a probe row is
# only as reliable as those phases (write_summary's skipped-step flag).
PROBE_STAGE_TRAINING_MODES = {
    "ssn": ("ssn_only", "combined", "ssn_rmspe"),
}


def load_source_model(source_cell: dict, source_name: str, label: str):
    """Rebuild the model of a completed learned run and load its end-of-run
    weights (``<run_dir>/checkpoints/final_models/``, the weights its recorded
    evaluation used).

    The model is built from the run's OWN saved ``config.yaml``, not from
    today's preset, so cells trained under an older preset (e.g. before a
    default flip) stay loadable. Returns ``(model, saved_cfg, checkpoint)``.
    """
    import torch

    from src.models import ModelGenerator
    from src.steering_vector_generator import SteeringVectorGenerator
    from src.system_model import SystemModel
    from src.utils import device

    run_dir = source_cell.get("run_dir")
    if not run_dir:
        raise RuntimeError(f"{label}: the completed cell of '{source_name}' records no run_dir, "
                           f"so its checkpoint cannot be located")
    run_dir = Path(run_dir)
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"{label}: {cfg_path} is missing -- was the run directory of "
                                f"'{source_name}' deleted? The probe needs its checkpoint")
    saved: SimulationConfig = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(SimulationConfig), OmegaConf.load(cfg_path)))

    SteeringVectorGenerator.reset_instance()
    model_gen = (ModelGenerator()
                 .set_model_type(saved.model.model_type)
                 .set_system_model(SystemModel(saved.system_model))
                 .set_model_params(dict(saved.model.model_params))
                 .set_model())
    checkpoint = run_dir / "checkpoints" / "final_models" / model_gen.model.get_model_file_name()
    if not checkpoint.exists():
        raise FileNotFoundError(f"{label}: checkpoint {checkpoint} not found -- the probe needs "
                                f"the trained weights of '{source_name}' (rerun it if the "
                                f"checkpoints were deleted)")
    model_gen.model.load_state_dict(torch.load(checkpoint, map_location=device))
    model = model_gen.model.to(device).eval()
    logger.info("%s: loaded %s from %s", label, saved.model.model_type, checkpoint)
    return model, saved, checkpoint


class _ProbeReconstructor:
    """CovReconstructor: trained-model stage -> classical completion."""

    def __init__(self, model, stage: str, completion):
        self.model = model
        self.extract = PROBE_STAGE_COVARIANCE[stage]
        self.completion = completion

    def __call__(self, x):
        return self.completion.from_covariance(self.extract(self.model, x))


def evaluate_probe(method: MethodSpec, run_cfg: SimulationConfig, source_cell: dict,
                   label: str) -> Tuple[Dict[str, dict], Path]:
    """Evaluate ``method.covariance_reconstruction`` + ``method.algorithm`` on
    the ``method.probe_stage`` covariance of the source run's trained model,
    over the shared test set of this (sweep value, round).

    Returns ``(metrics, checkpoint used)``.
    """
    from src.methods_pack.cov_reconstruct import get_cov_reconstruction_method
    from src.steering_vector_generator import SteeringVectorGenerator
    from src.system_model import SystemModel

    model, saved, checkpoint = load_source_model(source_cell, method.probe_from, label)

    # The probe must score the very test data its source cell was scored on.
    mismatch = {f.name: (getattr(saved.system_model, f.name), getattr(run_cfg.system_model, f.name))
                for f in fields(SystemModelParams)
                if getattr(saved.system_model, f.name) != getattr(run_cfg.system_model, f.name)}
    if mismatch:
        raise RuntimeError(
            f"{label}: the '{method.probe_from}' run in {checkpoint.parents[2]} was trained and "
            f"evaluated under different system params than this round's shared dataset "
            f"(saved, current): {mismatch}. That cell predates the current experiment "
            f"definition -- delete it and rerun '{method.probe_from}' for this round")

    SteeringVectorGenerator.reset_instance()
    system_model = SystemModel(run_cfg.system_model)
    completion = get_cov_reconstruction_method(
        method.covariance_reconstruction, system_model, **(method.cov_recon_params or {}))
    if not hasattr(completion, "from_covariance"):
        raise RuntimeError(f"{label}: '{method.covariance_reconstruction}' resolved to "
                           f"{type(completion).__name__}, which cannot start from a covariance "
                           f"(ULA arrays and coherent-signal smoothing wrappers are unsupported)")
    cov_recon = _ProbeReconstructor(model, str(method.probe_stage).lower(), completion)

    metrics = _evaluate_classical(run_cfg, system_model, cov_recon, method.algorithm)
    SteeringVectorGenerator.reset_instance()
    return metrics, checkpoint


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _sort_key(value):
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, str(value))


# A training phase that skipped more than this share of its optimizer steps
# (backward() failed, see train_model) marks the row UNRELIABLE in summary.csv and
# the printed table: whatever that phase trains saw only part of the data, if any.
SKIP_FRAC_UNRELIABLE = 0.10


def _worst_skip(cell: Optional[dict], modes=None) -> Optional[Tuple[float, str]]:
    """``(skipped fraction, phase name)`` of the cell's training phase that skipped
    the largest share of its optimizer steps -- among the phases whose training_mode
    is in ``modes`` when given. None without skip telemetry (classical rows, or
    cells recorded without it)."""
    if not cell:
        return None
    phases = cell.get("phases")
    if not phases:  # single-phase run: the cell totals are its one phase
        phases, modes = [{"name": "training", "optimizer_steps": cell.get("optimizer_steps"),
                          "skipped_steps": cell.get("skipped_steps")}], None
    worst = None
    for p in phases:
        if modes is not None and p.get("training_mode") not in modes:
            continue
        done, skipped = p.get("optimizer_steps"), p.get("skipped_steps")
        if done is None or skipped is None or done + skipped == 0:
            continue
        frac = skipped / (done + skipped)
        if worst is None or frac > worst[0]:
            worst = (frac, p.get("name"))
    return worst


def _row_skip(cells: Dict[str, dict], methods: Dict[str, MethodSpec], sweep_value,
              method: str, rnd: int) -> Optional[Tuple[float, str]]:
    """Skipped-step exposure of one result row. A learned row reads its own cell; a
    probe row inherits from the phases of its source cell that train the probed stage;
    baselines and harvests (classical computations) have none."""
    m = methods.get(method)
    if m is not None and m.kind == "probe":
        worst = _worst_skip(cells.get(ResultsStore.key(sweep_value, m.probe_from, rnd)),
                            PROBE_STAGE_TRAINING_MODES.get(str(m.probe_stage).lower()))
        return (worst[0], f"{m.probe_from}/{worst[1]}") if worst else None
    if m is None or m.kind == "learned":
        return _worst_skip(cells.get(ResultsStore.key(sweep_value, method, rnd)))
    return None


def write_summary(store: ResultsStore, exp: ExperimentConfig,
                  method_names: List[str], exp_dir: Path) -> Path:
    """Aggregate rounds into mean/std per (criterion, sweep value, method);
    write summary.csv and print one table per criterion.

    ``max_skip_frac`` is the largest share of optimizer steps any training phase
    behind the row skipped (over its rounds; blank without telemetry), and ``flag``
    names the rounds/phases above SKIP_FRAC_UNRELIABLE."""
    groups: Dict[tuple, List[float]] = {}
    acc_groups: Dict[tuple, List[float]] = {}
    skip_groups: Dict[tuple, List[tuple]] = {}   # key -> [(round, frac, phase)]
    cells = store.cells()
    methods = {m.name: m for m in exp.methods}
    for row in store.rows():
        key = (row["criterion"], row["sweep_value"], row["method"])
        groups.setdefault(key, []).append(row["loss"])
        acc_groups.setdefault(key, []).append(row["accuracy"])
        worst = _row_skip(cells, methods, row["sweep_value"], row["method"], row["round"])
        if worst is not None:
            skip_groups.setdefault(key, []).append((row["round"], *worst))

    def skip_summary(key):
        entries = sorted(skip_groups.get(key, []), key=lambda e: e[0])
        if not entries:
            return None, ""
        bad = [f"r{rnd} {phase} skipped {frac:.0%}" for rnd, frac, phase in entries
               if frac > SKIP_FRAC_UNRELIABLE]
        return max(e[1] for e in entries), ("UNRELIABLE: " + "; ".join(bad)) if bad else ""

    def stats(losses):
        vals = [v for v in losses if v is not None]
        if not vals:
            return None, None, 0
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        return mean, std, len(vals)

    sweep_param = exp.sweep.param if exp.sweep else None
    csv_path = exp_dir / "summary.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["criterion", "sweep_param", "sweep_value", "method",
                         "mean_loss", "std_loss", "rounds", "mean_acc", "std_acc",
                         "max_skip_frac", "flag"])
        for (crit, sv, meth), losses in sorted(
                groups.items(), key=lambda kv: (kv[0][0], _sort_key(kv[0][1]), str(kv[0][2]))):
            mean, std, n = stats(losses)
            # Enumeration accuracy is only produced when a model-order estimator is
            # configured; it stays blank otherwise.
            acc_mean, acc_std, _ = stats(acc_groups.get((crit, sv, meth), []))
            max_skip, flag = skip_summary((crit, sv, meth))
            writer.writerow([crit, sweep_param or "", "" if sv is None else sv,
                             meth, mean, std, n,
                             "" if acc_mean is None else acc_mean,
                             "" if acc_std is None else acc_std,
                             "" if max_skip is None else round(max_skip, 4), flag])

    flagged = {key for key in groups if skip_summary(key)[1]}
    for crit, sv, meth in sorted(flagged, key=lambda k: (k[0], _sort_key(k[1]), str(k[2]))):
        logger.warning("%s @ %s=%s (%s): %s", meth, sweep_param or "run", sv, crit,
                       skip_summary((crit, sv, meth))[1])
    for crit in sorted({k[0] for k in groups}):
        _print_table(crit, groups, stats, method_names, sweep_param, exp.name, flagged)

    logger.info("Summary written to %s", csv_path)
    return csv_path


def _print_table(crit, groups, stats, method_names, sweep_param, exp_name, flagged=()):
    methods = [m for m in method_names
               if any(k[0] == crit and k[2] == m for k in groups)]
    if not methods:
        return
    sweep_values = sorted({k[1] for k in groups if k[0] == crit}, key=_sort_key)
    col = max(12, max(len(m) for m in methods) + 2)
    row_label = sweep_param or "run"
    width = 10 + 3 + len(methods) * (col + 3)

    print("\n" + "=" * width)
    print(f"  {exp_name}  --  {crit}  (mean over rounds)")
    print("=" * width)
    print(f"{row_label:>10} | " + " | ".join(f"{m:>{col}}" for m in methods))
    print("-" * width)
    for sv in sweep_values:
        cells = []
        for m in methods:
            mean, _, n = stats(groups.get((crit, sv, m), []))
            mark = "*" if (crit, sv, m) in flagged else ""
            cells.append(f"{mean:>{col - len(mark)}.4f}{mark}" if mean is not None
                         else f"{'N/A':>{col}}")
        label = "single" if sv is None else f"{sv:g}" if isinstance(sv, (int, float)) else str(sv)
        print(f"{label:>10} | " + " | ".join(cells))
    print("=" * width)
    if any(k[0] == crit for k in flagged):
        print(f"* UNRELIABLE: a training phase skipped more than {SKIP_FRAC_UNRELIABLE:.0%} "
              f"of its optimizer steps (backward failed); see the flag column of summary.csv")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def _sweep_tag(exp: ExperimentConfig, sweep_value) -> str:
    if exp.sweep is None or sweep_value is None:
        return "single"
    return f"{exp.sweep.param}{sweep_value}"


def _build_cfg(exp_raw: DictConfig, method: Optional[MethodSpec], sweep_value,
               smoke_test: bool, round_idx: int = 0) -> SimulationConfig:
    cfg = build_run_config(exp_raw, method, sweep_value, round_idx=round_idx)
    if smoke_test:
        apply_smoke_overrides(cfg)
    return cfg


def _selected_methods(exp: ExperimentConfig, methods: Optional[List[str]]) -> List[MethodSpec]:
    if not methods:
        return list(exp.methods)
    unknown = set(methods) - {m.name for m in exp.methods}
    if unknown:
        raise ValueError(f"--methods {sorted(unknown)} not defined in the experiment "
                         f"(available: {[m.name for m in exp.methods]})")
    return [m for m in exp.methods if m.name in methods]


def prepare_datasets(exp: ExperimentConfig, exp_raw: DictConfig,
                     sweep_values: Optional[List[Any]] = None,
                     methods: Optional[List[str]] = None,
                     smoke_test: bool = False,
                     rounds: Optional[int] = None) -> None:
    """Materialize every dataset file an experiment needs, without running
    any method.

    For a large shared dataset (e.g. millions of samples), call this once
    up front so the file already exists before splitting a sweep over many
    parallel runs -- ``ensure_datasets`` has no lock, so concurrent runs that
    all see the file missing would race to create it at once.

    Each round is an independent realization (dataset seed ``base + round``), so
    every (round, sweep value) has its own file; loop over rounds to pre-warm
    them all.
    """
    rounds = exp.rounds if rounds is None else rounds
    learned = [m for m in _selected_methods(exp, methods) if m.kind == "learned"]
    values: List[Any] = exp.sweep.values if exp.sweep else [None]
    if sweep_values is not None:
        if exp.sweep is None:
            raise ValueError("--sweep-values given but the experiment defines no sweep")
        values = sweep_values

    for rnd in range(rounds):
        for sweep_value in values:
            work = [(_build_cfg(exp_raw, m, sweep_value, smoke_test, round_idx=rnd),
                     ("train", "test"))
                    for m in learned]
            if work:
                ensure_datasets(work)


# ---------------------------------------------------------------------------
# Store inspection and recovery (--status / --recover: login-node commands)
# ---------------------------------------------------------------------------

def _run_dir_key(run_dir: Path) -> str:
    """``<date>_<time>_<jobid>_<method>_<tag>_r<rnd>`` (make_run_dir) -> ``<method>_<tag>_r<rnd>``."""
    return "_".join(run_dir.name.split("_")[3:])


def _config_diff(saved_path: Path, cfg: SimulationConfig) -> List[str]:
    """Top-level config sections in which a run's saved config differs from ``cfg``."""
    # Saved configs are completed with today's defaults first, so a field added
    # later (with a default that keeps old behaviour) does not count as a change.
    saved = OmegaConf.to_container(
        OmegaConf.merge(OmegaConf.structured(SimulationConfig), OmegaConf.load(saved_path)),
        resolve=True)
    now = OmegaConf.to_container(OmegaConf.structured(cfg), resolve=True)
    return [k for k in sorted(set(saved) | set(now)) if saved.get(k) != now.get(k)]


def recover_cells(exp: ExperimentConfig, exp_raw: DictConfig, store: ResultsStore,
                  exp_dir: Path, rounds: int, values: List[Any], selected: List[MethodSpec],
                  seed: Optional[int], smoke_test: bool = False) -> int:
    """Re-record every learned cell missing from the store whose run directory
    holds a finished run -- ``metrics/results.json`` (the raw ``evaluate()``
    dict a cell mirrors) plus ``checkpoints/final_models/`` -- trained under the
    configuration the experiment builds today. Returns the number recovered.

    Classical rows (baselines, probes, harvests) are not recovered: the next
    run recomputes them in seconds. Per-run telemetry (train time, epochs) is
    not persisted on disk, so a recovered cell carries ``status: recovered``
    and no telemetry. Its seed comes from the run dir's ``seed.txt``; for older
    run dirs without one it is ``seed + round`` if ``seed`` is given, else None.
    """
    runs_dir = exp_dir / "runs"
    by_key: Dict[str, List[Path]] = {}
    if runs_dir.exists():
        for d in sorted(runs_dir.iterdir()):  # names start with a timestamp: chronological
            if d.is_dir():
                by_key.setdefault(_run_dir_key(d), []).append(d)
    recovered = 0
    for rnd in range(rounds):
        for sweep_value in values:
            tag = _sweep_tag(exp, sweep_value)
            for m in selected:
                if m.kind != "learned" or store.is_done(sweep_value, m.name, rnd):
                    continue
                cfg = _build_cfg(exp_raw, m, sweep_value, smoke_test, round_idx=rnd)
                label = f"{m.name}@{tag} r{rnd}"
                for run_dir in reversed(by_key.get(f"{m.name}_{tag}_r{rnd}", [])):  # newest first
                    results = run_dir / "metrics" / "results.json"
                    final = run_dir / "checkpoints" / "final_models"
                    if not results.exists() or not (final.is_dir() and any(final.iterdir())):
                        logger.info("Recover %s: %s did not finish (no results.json / final "
                                    "checkpoint), skipping", label, run_dir.name)
                        continue
                    diff = _config_diff(run_dir / "config.yaml", cfg)
                    if diff:
                        logger.warning("Recover %s: %s was trained under a different config "
                                       "(differs in %s), skipping", label, run_dir.name, diff)
                        continue
                    with open(results) as f:
                        result = json.load(f)
                    metrics = extract_metrics(result, result_key=m.result_key,
                                              model_type=cfg.model.model_type, label=label)
                    seed_file = run_dir / RUN_SEED_FILE
                    if seed_file.exists():
                        run_seed = int(seed_file.read_text().strip())
                    else:  # run dirs written before the seed file existed
                        run_seed = seed + rnd if seed is not None else None
                    store.record(sweep_value, m.name, rnd, metrics, result=result,
                                 run_dir=run_dir, seed=run_seed,
                                 samples_size=cfg.training.samples_size,
                                 snr=cfg.system_model.snr,
                                 config_path=run_dir / "config.yaml",
                                 checkpoint_path=run_dir / "checkpoints",
                                 status="recovered")
                    logger.info("Recovered %s from %s", label, run_dir)
                    recovered += 1
                    break
    return recovered


def _ranges(xs: List[int]) -> str:
    """[0, 1, 2, 5, 7, 8] -> 'r0-2,r5,r7-8'."""
    out, i = [], 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(f"r{xs[i]}" if i == j else f"r{xs[i]}-{xs[j]}")
        i = j + 1
    return ",".join(out)


def format_status(store: ResultsStore, exp: ExperimentConfig, rounds: int,
                  values: List[Any], selected: List[MethodSpec]) -> str:
    """One row per method: completed rounds per sweep value, then the missing cells."""
    cells = store.cells()
    tags = [_sweep_tag(exp, v) for v in values]
    name_w = max([len("method")] + [len(m.name) for m in selected])
    col_w = max([len(f"{rounds}/{rounds}")] + [len(t) for t in tags])
    lines = [f"{'method':<{name_w}}  " + "  ".join(f"{t:>{col_w}}" for t in tags) + "  missing"]
    done = total = 0
    for m in selected:
        counts, missing = [], []
        for v, t in zip(values, tags):
            have = [r for r in range(rounds) if store.key(v, m.name, r) in cells]
            counts.append(f"{len(have)}/{rounds}")
            gap = sorted(set(range(rounds)) - set(have))
            if gap:
                missing.append(f"{t}: {_ranges(gap)}")
            done += len(have)
            total += rounds
        lines.append(f"{m.name:<{name_w}}  " + "  ".join(f"{c:>{col_w}}" for c in counts)
                     + "  " + ("; ".join(missing) if missing else "-"))
    lines.append(f"{done}/{total} cells complete")
    return "\n".join(lines)


def inspect_experiment(exp: ExperimentConfig, exp_raw: DictConfig, output_dir="outputs",
                       seed: Optional[int] = None, rounds: Optional[int] = None,
                       sweep_values: Optional[List[Any]] = None,
                       methods: Optional[List[str]] = None,
                       smoke_test: bool = False, recover: bool = False) -> Path:
    """``--status`` / ``--recover``: print which cells are complete and, with
    ``recover``, first rebuild missing learned cells from their run dirs (moving
    a corrupt progress.json aside). Trains and evaluates nothing."""
    seed = exp.seed if seed is None else seed
    rounds = exp.rounds if rounds is None else rounds
    selected = _selected_methods(exp, methods)
    values: List[Any] = list(exp.sweep.values) if exp.sweep else [None]
    if sweep_values is not None:
        if exp.sweep is None:
            raise ValueError("--sweep-values given but the experiment defines no sweep")
        values = sweep_values

    exp_dir = experiment_dir(output_dir, exp, smoke_test)
    store_path = exp_dir / "progress.json"
    if recover:
        backup = ResultsStore.quarantine_if_corrupt(store_path)
        if backup is not None:
            logger.warning("%s was not valid JSON; moved it to %s and rebuilding from %s",
                           store_path, backup, exp_dir / "runs")
    store = ResultsStore(store_path)
    if recover:
        n = recover_cells(exp, exp_raw, store, exp_dir, rounds, values, selected, seed,
                          smoke_test=smoke_test)
        logger.info("Recovered %d learned cell(s) into %s", n, store_path)
    if store.lock_path.exists():
        logger.warning("%s exists: a job is recording right now, or one died holding it "
                       "(taken over automatically after %.0f s)",
                       store.lock_path, store.LOCK_STALE_S)
    stale_tmp = [p.name for p in exp_dir.glob(".progress.json.*.tmp")]
    if stale_tmp:
        logger.warning("Leftover temp file(s) in %s, safe to delete: %s", exp_dir, stale_tmp)
    print(f"\n{exp.name}: {store_path}")
    print(format_status(store, exp, rounds, values, selected))
    return exp_dir


def run_experiment(exp: ExperimentConfig, exp_raw: DictConfig, output_dir="outputs",
                   seed: Optional[int] = None, rounds: Optional[int] = None,
                   sweep_values: Optional[List[Any]] = None,
                   methods: Optional[List[str]] = None,
                   smoke_test: bool = False, fresh: bool = False) -> Path:
    """Run one experiment end to end; returns the experiment directory."""
    from run_simulation import SimulationRunner
    from src.utils import resolve_seed, set_unified_seed

    given = exp.seed if seed is None else seed
    seed = resolve_seed(given)
    logger.info("Base seed: %d%s; round r uses seed + r", seed,
                "" if given is not None else " (random; pass --seed to fix it)")
    rounds = exp.rounds if rounds is None else rounds

    selected = _selected_methods(exp, methods)

    values: List[Any] = exp.sweep.values if exp.sweep else [None]
    if sweep_values is not None:
        if exp.sweep is None:
            raise ValueError("--sweep-values given but the experiment defines no sweep")
        values = sweep_values

    exp_dir = experiment_dir(output_dir, exp, smoke_test)
    exp_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(exp_raw, exp_dir / "experiment.yaml")

    store_path = exp_dir / "progress.json"
    if fresh and store_path.exists():
        backup = store_path.with_name(
            f"progress_{datetime.now():%Y%m%d_%H%M%S}.json.bak")
        store_path.replace(backup)
        logger.info("--fresh: previous progress moved to %s", backup)
    store = ResultsStore(store_path)

    learned = [m for m in selected if m.kind == "learned"]
    baselines = [m for m in selected if m.kind == "baseline"]
    probes = [m for m in selected if m.kind == "probe"]
    harvests = [m for m in selected if m.kind == "harvest"]

    for rnd in range(rounds):
        for sweep_value in values:
            tag = _sweep_tag(exp, sweep_value)
            logger.info("=== %s | %s | round %d/%d ===", exp.name, tag, rnd + 1, rounds)

            run_cfgs = {m.name: _build_cfg(exp_raw, m, sweep_value, smoke_test, round_idx=rnd)
                        for m in learned}
            pending_learned = [m for m in learned
                               if not store.is_done(sweep_value, m.name, rnd)]
            pending_baselines = [m for m in baselines + probes
                                 if not store.is_done(sweep_value, m.name, rnd)]

            # Explicit shared-dataset step, before any method runs.
            work = [(run_cfgs[m.name], ("train", "test"))
                    for m in pending_learned]
            if pending_baselines and not pending_learned:
                work.append((_build_cfg(exp_raw, None, sweep_value, smoke_test, round_idx=rnd), ("test",)))
            if work:
                ensure_datasets(work)

            for m in learned:
                if store.is_done(sweep_value, m.name, rnd):
                    logger.info("Skipping %s (%s, round %d): already completed",
                                m.name, tag, rnd)
                    continue
                cfg = run_cfgs[m.name]
                # Resolved before the run dir exists, so a bad spec fails fast.
                pretrained = resolve_pretrained(m.pretrained, sweep_value, rnd)
                run_seed = seed + rnd
                set_unified_seed(run_seed)
                run_dir = make_run_dir(exp_dir / "runs", f"{m.name}_{tag}_r{rnd}")
                save_config(cfg, run_dir)
                (run_dir / RUN_SEED_FILE).write_text(f"{run_seed}\n")  # read back by --recover
                logger.info("Running %s (%s, round %d, seed %d) -> %s",
                            m.name, tag, rnd, run_seed, run_dir)
                runner = SimulationRunner(cfg, output_dir=run_dir)
                if pretrained:
                    logger.info("%s (%s, round %d): warm start from %s", m.name, tag, rnd, pretrained)
                result = runner.run(pretrained_model_path=pretrained)
                run_meta = getattr(runner, "last_run_meta", {}) or {}
                save_metrics(result, run_dir)
                metrics = extract_metrics(result, result_key=m.result_key,
                                          model_type=cfg.model.model_type,
                                          label=f"{m.name}@{tag}")
                store.record(
                    sweep_value, m.name, rnd, metrics, result=result,
                    run_dir=run_dir, seed=run_seed,
                    samples_size=cfg.training.samples_size,
                    snr=cfg.system_model.snr,
                    train_time_s=run_meta.get("train_time_s"),
                    eval_time_s=run_meta.get("eval_time_s"),
                    optimizer_steps=run_meta.get("optimizer_steps"),
                    completed_epochs=run_meta.get("completed_epochs"),
                    best_epoch=run_meta.get("best_epoch"),
                    skipped_steps=run_meta.get("skipped_steps"),
                    phases=run_meta.get("phases"),
                    config_path=run_dir / "config.yaml",
                    checkpoint_path=run_dir / "checkpoints",
                    status="completed",
                    pretrained=pretrained,
                )

            for m in baselines:
                if store.is_done(sweep_value, m.name, rnd):
                    logger.info("Skipping baseline %s (%s, round %d): already completed",
                                m.name, tag, rnd)
                    continue
                run_seed = seed + rnd
                set_unified_seed(run_seed)
                logger.info("Evaluating baseline %s (%s: %s + %s)", m.name, tag,
                            m.covariance_reconstruction, m.algorithm)
                cfg = _build_cfg(exp_raw, m, sweep_value, smoke_test, round_idx=rnd)
                metrics = evaluate_baseline(m, cfg)
                store.record(sweep_value, m.name, rnd, metrics, seed=run_seed)

            for m in probes:
                if store.is_done(sweep_value, m.name, rnd):
                    logger.info("Skipping probe %s (%s, round %d): already completed",
                                m.name, tag, rnd)
                    continue
                source_cell = store.get(sweep_value, m.probe_from, rnd)
                if source_cell is None:
                    raise RuntimeError(
                        f"Probe method '{m.name}' needs a completed run of "
                        f"'{m.probe_from}' at {tag} round {rnd}; run it first "
                        f"(or include it in --methods).")
                run_seed = seed + rnd
                set_unified_seed(run_seed)
                label = f"{m.name}@{tag} r{rnd}"
                logger.info("Evaluating probe %s (%s: %s.%s -> %s + %s)", m.name, tag,
                            m.probe_from, m.probe_stage, m.covariance_reconstruction,
                            m.algorithm)
                cfg = _build_cfg(exp_raw, m, sweep_value, smoke_test, round_idx=rnd)
                metrics, checkpoint = evaluate_probe(m, cfg, source_cell, label)
                store.record(sweep_value, m.name, rnd, metrics, seed=run_seed,
                             harvested_from=m.probe_from, checkpoint_path=checkpoint)

            for m in harvests:
                if store.is_done(sweep_value, m.name, rnd):
                    continue
                source_cell = store.get(sweep_value, m.harvest_from, rnd)
                if source_cell is None or not source_cell.get("result"):
                    raise RuntimeError(
                        f"Harvest method '{m.name}' needs a completed run of "
                        f"'{m.harvest_from}' at {tag} round {rnd}; run it first "
                        f"(or include it in --methods).")
                metrics = extract_metrics(source_cell["result"],
                                          result_key=m.result_key,
                                          label=f"{m.name}@{tag}")
                store.record(sweep_value, m.name, rnd, metrics,
                             harvested_from=m.harvest_from)
                logger.info("Harvested %s from %s (%s)", m.name, m.harvest_from, tag)

    write_summary(store, exp, [m.name for m in selected], exp_dir)
    return exp_dir
