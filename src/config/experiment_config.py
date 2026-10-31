"""Experiment configuration: one YAML per experiment + reusable model presets.

An *experiment* is a declarative YAML file (``src/config/experiments/*.yaml``)
that defines a shared scenario (system model, dataset, optional parameter
sweep) and a list of *methods* to compare on it:

* ``kind: learned``  -- a trainable model. References a *preset*
  (``src/config/presets/<name>.yaml``) holding the big ``model_params`` /
  ``training_phases`` / evaluation blocks, optionally overridden inline.
* ``kind: baseline`` -- a classical method (covariance reconstruction +
  subspace algorithm) evaluated standalone on the shared test set, no training.
* ``kind: harvest``  -- a result already computed for free inside a learned
  method's ADMM evaluation (e.g. classical SNCR-ADMM at 500 iterations, or the
  CRB bound), extracted by key from that method's result dict.
* ``kind: probe``    -- a classical completion + subspace algorithm run on an
  *intermediate* covariance of a learned method's trained model (e.g. the SSN
  surrogate covariance inside DUNES, before PC_DUNES). No training: the source
  run's checkpoint is loaded from its run directory, so it also fills rounds
  that were trained before the probe was added.

Per-run :class:`SimulationConfig` objects are built by ``build_run_config``
from structured defaults + experiment sections + preset + method overrides --
never from an existing full model YAML -- so no field ever needs to be
"cleared".

Fairness guarantees enforced at load time:

* methods cannot override any field that participates in the dataset filename
  (``set_dataset_filename``) or the dataset size/split -- every method at a
  given sweep point therefore loads the identical dataset file;
* ``harvest`` methods must point at a learned method whose evaluation actually
  produces the requested result key.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from omegaconf import DictConfig, OmegaConf

from src.config.simulation_config import (
    ADMMCovarianceReconstructionParams,
    SimulationConfig,
    SystemModelParams,
)

CONFIG_DIR = Path(__file__).resolve().parent
PRESETS_DIR = CONFIG_DIR / "presets"
EXPERIMENTS_DIR = CONFIG_DIR / "experiments"

METHOD_KINDS = ("learned", "baseline", "harvest", "probe")

# Preset files may only define these top-level sections; system_model /
# commands / scenario / dataset belong to the experiment (or the runner).
_PRESET_ALLOWED_KEYS = {"model", "training", "evaluation"}

# Training fields that determine the shared dataset (size and train/val/test
# partitioning). They come from the experiment's ``dataset:`` block only;
# presets and per-method overrides must not touch them.
_SHARED_DATASET_TRAINING_FIELDS = ("samples_size", "train_test_ratio", "max_M")

# Sweep params that are NOT SystemModelParams fields. These are written onto the
# per-run ``training`` section instead of ``system_model`` (see build_run_config).
# ``samples_size`` lets an experiment sweep the training-set size directly; the
# sentinel value "full" resolves to the experiment's configured full size.
_TRAINING_SWEEP_PARAMS = frozenset({"samples_size"})

# Names accepted by src.methods_pack.cov_reconstruct.get_cov_reconstruction_method.
KNOWN_COV_RECONSTRUCTIONS = ("sample", "averaging", "admm", "admm_cvxpy", "spa")
# Reconstructors whose output is a *virtual-ULA* covariance. Only ESPRIT can
# consume it: MUSIC's search grid is built on the physical array
# (src/evaluation.py::get_model_based_method), so it would silently mis-slice.
_VIRTUAL_ARRAY_RECONSTRUCTIONS = ("averaging", "admm", "admm_cvxpy", "spa")

# `probe` methods: intermediate covariance a trained learned model exposes ->
# the model_type prefix whose models have that stage. The extraction itself is
# src/experiment.py:PROBE_STAGE_COVARIANCE (the model classes are untouched).
PROBE_STAGES = {"ssn": "DUNES"}
# Completions that can start from a covariance instead of snapshots, i.e. that
# implement ``from_covariance`` (src/methods_pack/cov_reconstruct.py).
PROBE_COV_RECONSTRUCTIONS = ("averaging",)

# `pretrained` warm starts may name the checkpoint per sweep value / round.
_PRETRAINED_PLACEHOLDERS = frozenset({"value", "round"})
_PRETRAINED_CELL_PREFIX = "cell:"

# The runner owns data creation (ensure_dataset) and sweeping; per-run configs
# always get these commands so SimulationRunner never regenerates datasets.
_FIXED_COMMANDS = {
    "create_data": False,
    "save_dataset": False,
    "train_model": True,
    "evaluate_mode": True,
    "save_model": True,
    "plot_results": False,
    "num_spectrum_plots": 1,
    "save_plots": False,
}


@dataclass
class SweepSpec:
    """Sweep one SystemModelParams field over a list of values."""
    param: str
    values: List[Any] = field(default_factory=list)


@dataclass
class DatasetSpec:
    """Shared dataset definition -- identical for every method (fairness)."""
    samples_size: int
    train_test_ratio: float = 0.1
    dataset_seed: int = 42
    Tmax: Optional[int] = None
    # Optional load-time filter: drop samples with M > max_M (train AND test).
    # The dataset FILE is keyed by the full system_model.M range and stays
    # shared/unchanged; the filter is a Subset view applied at load time.
    max_M: Optional[int] = None


@dataclass
class MethodSpec:
    name: str                       # canonical row name in the results table
    kind: str = "learned"           # learned | baseline | harvest | probe

    # learned:
    preset: Optional[str] = None                    # src/config/presets/<preset>.yaml
    model: Optional[Dict[str, Any]] = None          # deep-merged over the preset's model
    training: Optional[Dict[str, Any]] = None       # over experiment training defaults
    evaluation: Optional[Dict[str, Any]] = None     # over experiment evaluation defaults
    # warm-start checkpoint: a path / glob / cell spec (resolve_pretrained), or a
    # mapping {sweep value: spec} pinning each sweep value's checkpoint explicitly
    pretrained: Optional[Any] = None

    # learned + harvest: key inside evaluate()'s result dict. For learned
    # methods it defaults to the unique key prefixed by the model type.
    result_key: Optional[str] = None

    # harvest: name of the learned method whose evaluation output to read.
    harvest_from: Optional[str] = None

    # baseline (standalone classical evaluation, no training) and probe:
    algorithm: Optional[str] = None                     # music | esprit | ...
    covariance_reconstruction: Optional[str] = None     # sample|averaging|admm|admm_cvxpy|spa
    cov_recon_params: Optional[Dict[str, Any]] = None   # e.g. {max_iter: 500}; spa: {solver, fallback_solver, noise, n_jobs, ...}

    # probe: learned method whose trained checkpoint (same sweep value + round)
    # is loaded, and which of its intermediate covariances (PROBE_STAGES) feeds
    # the classical completion + algorithm above.
    probe_from: Optional[str] = None
    probe_stage: Optional[str] = None


@dataclass
class ExperimentConfig:
    name: str
    system_model: SystemModelParams
    dataset: DatasetSpec
    methods: List[MethodSpec]
    admm_params: ADMMCovarianceReconstructionParams = field(
        default_factory=ADMMCovarianceReconstructionParams)
    training: Dict[str, Any] = field(default_factory=dict)     # shared training defaults
    evaluation: Dict[str, Any] = field(default_factory=dict)   # shared eval settings
    sweep: Optional[SweepSpec] = None                          # None => single point
    rounds: int = 1                                            # repetitions for averaging
    seed: Optional[int] = None                                 # process seed; None => random per job


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

_preset_cache: Dict[str, DictConfig] = {}


def load_preset(name: str) -> DictConfig:
    """Load (and cache) a model preset by name from ``src/config/presets/``."""
    if name not in _preset_cache:
        path = PRESETS_DIR / f"{name}.yaml"
        if not path.exists():
            available = sorted(p.stem for p in PRESETS_DIR.glob("*.yaml"))
            raise FileNotFoundError(
                f"Model preset '{name}' not found at {path}. Available presets: {available}")
        _preset_cache[name] = OmegaConf.load(path)
    return _preset_cache[name]


def load_experiment_config(path, overrides: Optional[List[str]] = None):
    """Load and validate an experiment YAML.

    Returns ``(exp, raw)``:

    * ``exp``  -- the typed :class:`ExperimentConfig` (for logic/validation);
    * ``raw``  -- the merged, *unresolved* ``DictConfig``. ``build_run_config``
      merges from this container so preset ``${admm_params.*}`` interpolations
      resolve against each per-run root, and so range params (``M: [1, 5]``)
      keep their YAML form until the final ``to_object``.

    ``overrides`` is an optional OmegaConf dotlist (e.g.
    ``["system_model.M=23"]``) merged over the file, for one-off CLI tweaks.
    """
    base = OmegaConf.structured(ExperimentConfig)
    raw = OmegaConf.merge(base, OmegaConf.load(str(path)))
    if overrides:
        raw = OmegaConf.merge(raw, OmegaConf.from_dotlist(list(overrides)))
    exp: ExperimentConfig = OmegaConf.to_object(raw)
    _validate_experiment(exp)
    return exp, raw


# ---------------------------------------------------------------------------
# Validation (fail fast at load time)
# ---------------------------------------------------------------------------

def _merged_evaluation(method: MethodSpec, exp: ExperimentConfig) -> dict:
    """The evaluation section a learned method's run config will end up with."""
    ev = OmegaConf.create(dict(exp.evaluation or {}))
    if method.preset:
        preset = load_preset(method.preset)
        if "evaluation" in preset:
            ev = OmegaConf.merge(ev, preset.evaluation)
    if method.evaluation:
        ev = OmegaConf.merge(ev, OmegaConf.create(dict(method.evaluation)))
    return OmegaConf.to_container(ev, resolve=False)


def _validate_learned(m: MethodSpec, errors: List[str]):
    if not m.preset:
        errors.append(f"learned method '{m.name}' must reference a preset "
                      f"(available: {sorted(p.stem for p in PRESETS_DIR.glob('*.yaml'))})")
        return
    for attr in ("harvest_from", "algorithm", "covariance_reconstruction", "cov_recon_params",
                 "probe_from", "probe_stage"):
        if getattr(m, attr) is not None:
            errors.append(f"learned method '{m.name}' must not set '{attr}'")
    try:
        preset = load_preset(m.preset)
    except FileNotFoundError as exc:
        errors.append(str(exc))
        return
    bad_keys = set(preset.keys()) - _PRESET_ALLOWED_KEYS
    if bad_keys:
        errors.append(f"preset '{m.preset}' contains forbidden top-level keys {sorted(bad_keys)}; "
                      f"presets may only define {sorted(_PRESET_ALLOWED_KEYS)}")
    if "model" not in preset or "model_type" not in preset.model:
        errors.append(f"preset '{m.preset}' must define model.model_type")
    if m.model and "model_type" in m.model:
        errors.append(f"method '{m.name}': overriding model.model_type inline is forbidden "
                      f"(a deep merge would keep the preset's stale model_params -- "
                      f"create/switch a preset instead)")
    if m.pretrained is not None:
        specs = m.pretrained.values() if isinstance(m.pretrained, dict) else [m.pretrained]
        for spec in specs:
            try:
                if not isinstance(spec, str):
                    raise ValueError(f"pretrained entries must be strings, got {spec!r}")
                _pretrained_parts(spec)
            except ValueError as exc:
                errors.append(f"method '{m.name}': {exc}")
    # Fairness guard: dataset size/split come from the experiment's dataset block only.
    for source, training in ((f"preset '{m.preset}'", preset.get("training")),
                             (f"method '{m.name}'", m.training)):
        if training:
            for f_name in _SHARED_DATASET_TRAINING_FIELDS:
                if f_name in training:
                    errors.append(f"{source} sets training.{f_name}; dataset size/split are "
                                  f"defined once in the experiment 'dataset:' block "
                                  f"(shared-dataset fairness guarantee)")


def _validate_harvest(m: MethodSpec, exp: ExperimentConfig, errors: List[str]):
    for attr in ("preset", "model", "training", "pretrained",
                 "algorithm", "covariance_reconstruction", "cov_recon_params",
                 "probe_from", "probe_stage"):
        if getattr(m, attr) is not None:
            errors.append(f"harvest method '{m.name}' must not set '{attr}'")
    if not m.harvest_from or not m.result_key:
        errors.append(f"harvest method '{m.name}' requires both 'harvest_from' and 'result_key'")
        return
    source = next((x for x in exp.methods if x.name == m.harvest_from), None)
    if source is None or source.kind != "learned":
        learned = [x.name for x in exp.methods if x.kind == "learned"]
        errors.append(f"harvest method '{m.name}': harvest_from='{m.harvest_from}' does not "
                      f"name a learned method (learned methods: {learned})")
        return
    # ADMMReconstructor_<algo>_<iters> keys only exist when the source method
    # runs the admm evaluation path with <iters> in its admm_iterations list.
    if m.result_key.startswith("ADMMReconstructor"):
        if not source.preset:
            return  # source already reported as invalid
        ev = _merged_evaluation(source, exp)
        if ev.get("covariance_reconstruction") != "admm":
            errors.append(f"harvest method '{m.name}': result_key '{m.result_key}' requires "
                          f"'{source.name}' to evaluate with covariance_reconstruction=admm "
                          f"(it uses '{ev.get('covariance_reconstruction')}')")
        iter_match = re.search(r"_(\d+)$", m.result_key)
        if iter_match and int(iter_match.group(1)) not in (ev.get("admm_iterations") or []):
            errors.append(f"harvest method '{m.name}': iteration {iter_match.group(1)} is not in "
                          f"'{source.name}' admm_iterations={ev.get('admm_iterations')}")


def _validate_baseline(m: MethodSpec, errors: List[str]):
    for attr in ("preset", "model", "training", "pretrained", "harvest_from",
                 "probe_from", "probe_stage"):
        if getattr(m, attr) is not None:
            errors.append(f"baseline method '{m.name}' must not set '{attr}'")
    if not m.algorithm or not m.covariance_reconstruction:
        errors.append(f"baseline method '{m.name}' requires both 'algorithm' and "
                      f"'covariance_reconstruction'")
        return
    recon = str(m.covariance_reconstruction).lower()
    if recon not in KNOWN_COV_RECONSTRUCTIONS:
        errors.append(f"baseline method '{m.name}': unknown covariance_reconstruction "
                      f"'{m.covariance_reconstruction}' (choose from {list(KNOWN_COV_RECONSTRUCTIONS)})")
    elif recon in _VIRTUAL_ARRAY_RECONSTRUCTIONS and str(m.algorithm).lower() != "esprit":
        errors.append(f"baseline method '{m.name}': '{recon}' outputs a virtual-ULA covariance; "
                      f"MUSIC's search grid uses the physical array -- use algorithm: esprit")


def _validate_probe(m: MethodSpec, exp: ExperimentConfig, errors: List[str]):
    for attr in ("preset", "model", "training", "pretrained", "harvest_from", "result_key"):
        if getattr(m, attr) is not None:
            errors.append(f"probe method '{m.name}' must not set '{attr}'")
    if not m.probe_from or not m.probe_stage:
        errors.append(f"probe method '{m.name}' requires both 'probe_from' and 'probe_stage'")
        return
    stage = str(m.probe_stage).lower()
    if stage not in PROBE_STAGES:
        errors.append(f"probe method '{m.name}': unknown probe_stage '{m.probe_stage}' "
                      f"(valid: {sorted(PROBE_STAGES)})")
        return
    source = next((x for x in exp.methods if x.name == m.probe_from), None)
    if source is None or source.kind != "learned":
        learned = [x.name for x in exp.methods if x.kind == "learned"]
        errors.append(f"probe method '{m.name}': probe_from='{m.probe_from}' does not name a "
                      f"learned method (learned methods: {learned})")
        return
    if source.preset:
        try:
            model_type = str(load_preset(source.preset).model.model_type)
        except Exception:
            model_type = "<invalid preset>"  # the source method reports its own error
        if not model_type.startswith(PROBE_STAGES[stage]):
            errors.append(f"probe method '{m.name}': stage '{stage}' needs a "
                          f"{PROBE_STAGES[stage]} source; '{source.name}' is a {model_type}")
    if not m.algorithm or not m.covariance_reconstruction:
        errors.append(f"probe method '{m.name}' requires both 'algorithm' and "
                      f"'covariance_reconstruction'")
        return
    recon = str(m.covariance_reconstruction).lower()
    if recon not in PROBE_COV_RECONSTRUCTIONS:
        errors.append(f"probe method '{m.name}': covariance_reconstruction '{recon}' cannot start "
                      f"from a covariance (choose from {list(PROBE_COV_RECONSTRUCTIONS)})")
    elif str(m.algorithm).lower() != "esprit":
        errors.append(f"probe method '{m.name}': '{recon}' outputs a virtual-ULA covariance; "
                      f"MUSIC's search grid uses the physical array -- use algorithm: esprit")


def _validate_experiment(exp: ExperimentConfig):
    errors: List[str] = []

    if not exp.methods:
        errors.append("experiment must define at least one method")
    names = [m.name for m in exp.methods]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        errors.append(f"duplicate method names: {duplicates}")

    if exp.sweep is not None:
        valid_params = {f.name for f in fields(SystemModelParams)} | set(_TRAINING_SWEEP_PARAMS)
        if exp.sweep.param not in valid_params:
            errors.append(f"sweep.param '{exp.sweep.param}' is not a sweepable field "
                          f"(valid SystemModelParams or {sorted(_TRAINING_SWEEP_PARAMS)})")
        if not exp.sweep.values:
            errors.append("sweep.values must not be empty")

    if exp.rounds < 1:
        errors.append(f"rounds must be >= 1 (got {exp.rounds})")

    for f_name in _SHARED_DATASET_TRAINING_FIELDS:
        if f_name in (exp.training or {}):
            errors.append(f"experiment training defaults set '{f_name}'; use the 'dataset:' "
                          f"block instead")

    for m in exp.methods:
        if isinstance(m.pretrained, dict):
            values = list(exp.sweep.values) if exp.sweep is not None else [None]
            missing = [v for v in values if _pretrained_entry(m.pretrained, v) is None]
            if missing:
                errors.append(f"method '{m.name}': the pretrained mapping has no entry for "
                              f"sweep value(s) {missing}")
        if m.kind not in METHOD_KINDS:
            errors.append(f"method '{m.name}': unknown kind '{m.kind}' (valid: {METHOD_KINDS})")
        elif m.kind == "learned":
            _validate_learned(m, errors)
        elif m.kind == "harvest":
            _validate_harvest(m, exp, errors)
        elif m.kind == "probe":
            _validate_probe(m, exp, errors)
        else:
            _validate_baseline(m, errors)

    if errors:
        raise ValueError("Invalid experiment config '" + exp.name + "':\n  - "
                         + "\n  - ".join(errors))


# ---------------------------------------------------------------------------
# Warm starts (MethodSpec.pretrained)
# ---------------------------------------------------------------------------

def _pretrained_parts(spec: str):
    """Syntax check of a ``pretrained`` spec (no filesystem access).

    Returns ``("cell", (results_dir, method, value, round))`` or ``("glob", spec)``.
    """
    import string

    names = {name for _, name, _, _ in string.Formatter().parse(spec) if name is not None}
    unknown = names - _PRETRAINED_PLACEHOLDERS
    if unknown:
        raise ValueError(f"pretrained '{spec}' uses unknown placeholders {sorted(unknown)} "
                         f"(valid: {sorted(_PRETRAINED_PLACEHOLDERS)})")
    if not spec.startswith(_PRETRAINED_CELL_PREFIX):
        return "glob", spec
    parts = spec[len(_PRETRAINED_CELL_PREFIX):].split("::")
    if len(parts) != 4 or not re.fullmatch(r"r(\d+|\{round\})", parts[3]):
        raise ValueError(f"pretrained '{spec}' must look like "
                         f"cell:<results_dir>::<method>::<sweep value|{{value}}|single>::r<round>")
    return "cell", tuple(parts)


def _single_checkpoint(path: Path, spec: str) -> Path:
    """A checkpoint file, or the one file in a run dir's checkpoints/final_models/."""
    if path.is_dir():
        files = sorted(p for p in (path / "checkpoints" / "final_models").glob("*") if p.is_file())
        if len(files) != 1:
            raise FileNotFoundError(f"pretrained '{spec}': expected exactly one checkpoint in "
                                    f"{path / 'checkpoints' / 'final_models'}, found {len(files)}")
        return files[0]
    if not path.is_file():
        raise FileNotFoundError(f"pretrained '{spec}': {path} does not exist")
    return path


def _pretrained_entry(mapping: dict, sweep_value: Any):
    """The mapping's spec for ``sweep_value`` (keys may be typed or strings)."""
    key = "single" if sweep_value is None else sweep_value
    for k, v in mapping.items():
        if k == key or str(k) == str(key):
            return v
    return None


def resolve_pretrained(spec: Any, sweep_value: Any = None,
                       round_idx: int = 0) -> Optional[str]:
    """Resolve a learned method's ``pretrained`` spec to one checkpoint file.

    ``spec`` may be a mapping {sweep value: spec} that pins each sweep value's source
    explicitly (e.g. to runs a later rerun of the source experiment must not replace).
    Forms (``{value}`` / ``{round}`` are filled with the run's sweep value / round):

    * a path or glob -- it must match exactly one entry; a matching directory is a
      run dir, whose ``checkpoints/final_models/`` must hold exactly one file;
    * ``cell:<results_dir>::<method>::<sweep value|{value}|single>::r<round>`` --
      the run dir that ``<results_dir>/progress.json`` records for that cell, looked
      up under ``<results_dir>/runs/`` by its basename, so a copy of results made
      elsewhere works and stale runs of the same name pattern are never picked.

    Relative paths resolve against the working directory (the repo root).
    """
    if spec is None:
        return None
    if isinstance(spec, dict):
        entry = _pretrained_entry(spec, sweep_value)
        if entry is None:
            raise KeyError(f"pretrained mapping has no entry for sweep value {sweep_value!r}")
        return resolve_pretrained(entry, sweep_value, round_idx)
    import glob
    import json

    kind, parts = _pretrained_parts(spec)
    fill = {"value": "single" if sweep_value is None else str(sweep_value),
            "round": str(round_idx)}
    if kind == "glob":
        pattern = parts.format(**fill)
        matches = sorted(glob.glob(pattern))
        if len(matches) != 1:
            raise FileNotFoundError(f"pretrained '{spec}' -> '{pattern}' matched {len(matches)} "
                                    f"entries (need exactly one): {matches[:5]}")
        return str(_single_checkpoint(Path(matches[0]), spec))

    results_dir, method, value, rnd = (p.format(**fill) for p in parts)
    key = f"{value}::{method}::{rnd}"  # ResultsStore.key format
    progress = Path(results_dir) / "progress.json"
    cells = json.loads(progress.read_text())["cells"]
    if key not in cells or not cells[key].get("run_dir"):
        raise KeyError(f"pretrained '{spec}': no cell '{key}' with a run_dir in {progress}")
    run_dir = Path(results_dir) / "runs" / Path(cells[key]["run_dir"]).name
    if not run_dir.is_dir():
        raise FileNotFoundError(f"pretrained '{spec}': run dir {run_dir} is missing (copy it "
                                f"from wherever {cells[key]['run_dir']} lives)")
    return str(_single_checkpoint(run_dir, spec))


# ---------------------------------------------------------------------------
# Per-run SimulationConfig construction
# ---------------------------------------------------------------------------

def build_run_config(exp_raw: DictConfig, method: Optional[MethodSpec] = None,
                     sweep_value: Any = None, round_idx: int = 0) -> SimulationConfig:
    """Build the SimulationConfig for one (method, sweep value, round) run.

    Merge order (later wins):
      1. structured SimulationConfig defaults;
      2. experiment system_model / admm_params / dataset / training / evaluation;
      3. the method's preset (learned methods only);
      4. the method's inline model / training / evaluation overrides;
      5. fixed commands (the runner owns data creation and sweeping);
      6. the sweep value, written onto system_model.

    ``round_idx`` shifts the dataset seed to ``dataset_seed + round_idx`` so every
    round is an independent, reproducible data + array-geometry realization while
    remaining identical across every method at that (sweep value, round). It flows
    into the dataset filename, the observation/label/split RNGs, and the steering
    vector generator's miscalibration draw -- all of which key off ``dataset_seed``.

    ``method=None`` (or a baseline / probe method) builds a method-independent
    config (used for dataset creation and standalone baseline / probe
    evaluation); its ``model`` section is a placeholder and must not be used to
    instantiate a model. A probe rebuilds the source model from the source
    run's own saved config instead.
    """
    layers = [OmegaConf.structured(SimulationConfig)]

    exp_layer = {
        "system_model": {
            **(OmegaConf.to_container(exp_raw.system_model, resolve=False) or {}),
            "dataset_seed": exp_raw.dataset.dataset_seed + round_idx,
            "Tmax": exp_raw.dataset.Tmax,
        },
        "admm_params": OmegaConf.to_container(exp_raw.admm_params, resolve=False) or {},
        "training": {
            **(OmegaConf.to_container(exp_raw.training, resolve=False) or {}),
            "samples_size": exp_raw.dataset.samples_size,
            "train_test_ratio": exp_raw.dataset.train_test_ratio,
            "max_M": exp_raw.dataset.max_M,
        },
        "evaluation": OmegaConf.to_container(exp_raw.evaluation, resolve=False) or {},
    }
    layers.append(OmegaConf.create(exp_layer))

    if method is not None and method.kind == "learned":
        layers.append(load_preset(method.preset))
        inline = {key: value for key, value in
                  (("model", method.model), ("training", method.training),
                   ("evaluation", method.evaluation)) if value}
        if inline:
            layers.append(OmegaConf.create(inline))
    else:
        # Placeholder so the required model_type field resolves; configs built
        # without a learned method are only used for dataset creation and
        # standalone baseline / probe evaluation, never to instantiate a model.
        layers.append(OmegaConf.create({"model": {"model_type": "_no_model_"}}))
        if method is not None and method.evaluation:
            layers.append(OmegaConf.create({"evaluation": method.evaluation}))

    layers.append(OmegaConf.create({"commands": dict(_FIXED_COMMANDS)}))

    cfg = OmegaConf.merge(*layers)
    if sweep_value is not None and exp_raw.sweep is not None:
        param = exp_raw.sweep.param
        if param in _TRAINING_SWEEP_PARAMS:
            # Training/dataset sweep target (e.g. samples_size). "full" resolves to
            # the experiment's configured full size, so the full size is written
            # exactly once (dataset.samples_size). Written onto training.* -- this
            # is what ensure_datasets and the data handler consume, so each size
            # gets its own dataset file via the existing size-keyed filename.
            value = sweep_value
            if (param == "samples_size" and isinstance(value, str)
                    and value.lower() == "full"):
                value = exp_raw.dataset.samples_size
            OmegaConf.update(cfg, f"training.{param}", int(value), merge=False)
        else:
            OmegaConf.update(cfg, f"system_model.{param}", sweep_value, merge=False)
    OmegaConf.resolve(cfg)
    return OmegaConf.to_object(cfg)
