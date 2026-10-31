"""Unified experiment runner CLI.

One experiment = one YAML under ``src/config/experiments/`` (scenario, shared
dataset, optional sweep, and the list of methods to compare); the big
per-model blocks live in reusable presets under ``src/config/presets/``. See
``src/config/experiment_config.py`` for the schema and
``src/experiment.py`` for the execution loop.

Usage:
    python run_experiment.py --experiment src/config/experiments/snr_sweep_mra7.yaml
    python run_experiment.py --experiment ... --smoke-test --device cpu
    python run_experiment.py --experiment ... --set system_model.M=23
    python run_experiment.py --experiment ... --sweep-values 0.0,0.025   # run only some sweep points
    python run_experiment.py --experiment ... --methods PC_DUNES,SNCR_500

Experiments are resumable: completed (sweep value, method, round) cells are
recorded in ``<output-dir>/<name>/progress.json`` and skipped on rerun
(``--fresh`` starts over). Single ad-hoc runs of one model still go through
``main.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.run_utils import (
    log_environment,
    resolve_device,
    set_headless_matplotlib,
    setup_logging,
)


def _parse_value(text: str):
    """Parse a CLI sweep value with the same type it has in YAML."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            continue
    return text


def _parse_list(text):
    return [item.strip() for item in text.split(",") if item.strip()] if text else None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a unified DUNES experiment defined by a single YAML file.")
    parser.add_argument("--experiment", required=True,
                        help="Path to the experiment YAML "
                             "(e.g. src/config/experiments/snr_sweep_mra7.yaml).")
    parser.add_argument("--output-dir", default="outputs",
                        help="Base directory; results go to <output-dir>/<experiment name>/.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Base process seed (round r uses seed+r). Default: the "
                             "experiment's `seed` if it sets one, else a random seed "
                             "(logged, and recorded in every cell and run dir).")
    parser.add_argument("--device", default="auto",
                        help="auto | cpu | cuda | cuda:0 ...")
    parser.add_argument("--rounds", type=int, default=None,
                        help="Override the experiment's number of rounds.")
    parser.add_argument("--sweep-values", default=None,
                        help="Comma-separated subset of sweep values to run "
                             "(to split a sweep over parallel runs, e.g. --sweep-values 0.0,0.025).")
    parser.add_argument("--sweep-index", type=int, default=None,
                        help="Select ONE sweep value by 0-based position (parallel run i runs "
                             "sweep value i). Indexes the experiment's sweep.values, or the "
                             "--sweep-values subset if given. Out-of-range indices exit "
                             "cleanly, so launching more runs than sweep values is harmless.")
    parser.add_argument("--methods", default=None,
                        help="Comma-separated subset of method names to run.")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Tiny run (500 samples, 2 epochs) into <name>_smoke/ to "
                             "sanity-check the pipeline end to end.")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore existing progress.json (backed up) and rerun everything.")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Only materialize the experiment's dataset file(s), then exit. "
                             "Run once before splitting a large sweep over parallel runs "
                             "(--sweep-values), so they don't race to create the same "
                             "dataset file concurrently.")
    parser.add_argument("--status", action="store_true",
                        help="Print which (sweep value, method, round) cells are complete in "
                             "outputs/<name>/progress.json and exit. No GPU needed.")
    parser.add_argument("--recover", action="store_true",
                        help="Rebuild learned cells missing from progress.json (e.g. after a "
                             "job crashed) from finished run dirs under outputs/<name>/runs/ "
                             "(metrics/results.json + final checkpoint, same config), then "
                             "print the status and exit. Classical rows are recomputed by "
                             "the next run. No GPU needed.")
    parser.add_argument("--set", nargs="*", default=None, metavar="KEY=VALUE",
                        help="OmegaConf dotlist overrides on the experiment file, "
                             "e.g. --set system_model.M=23 rounds=5.")
    return parser


def main():
    args = build_arg_parser().parse_args()

    # Must happen before importing anything that binds matplotlib's backend
    # or src.utils.device (i.e. before importing src.experiment).
    set_headless_matplotlib()
    device = resolve_device(args.device)

    from src.config.experiment_config import load_experiment_config
    from src.experiment import (experiment_dir, inspect_experiment, prepare_datasets,
                                run_experiment)

    exp, raw = load_experiment_config(args.experiment, overrides=args.set)

    exp_dir = experiment_dir(args.output_dir, exp, smoke_test=args.smoke_test)
    exp_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(exp_dir)
    logger.info("Experiment: %s (%s)", exp.name, Path(args.experiment).resolve())
    log_environment(logger, device=device)

    sweep_values = _parse_list(args.sweep_values)
    if sweep_values is not None:
        sweep_values = [_parse_value(v) for v in sweep_values]

    if args.sweep_index is not None:
        if exp.sweep is None:
            logger.error("--sweep-index given but experiment '%s' defines no sweep.", exp.name)
            raise SystemExit(2)
        effective = sweep_values if sweep_values is not None else list(exp.sweep.values)
        if not 0 <= args.sweep_index < len(effective):
            logger.info("--sweep-index %d is out of range for %d sweep value(s); "
                        "nothing to do (an over-sized --array is harmless).",
                        args.sweep_index, len(effective))
            return
        sweep_values = [effective[args.sweep_index]]
        logger.info("--sweep-index %d -> sweep %s=%r",
                    args.sweep_index, exp.sweep.param, sweep_values[0])

    if args.status or args.recover:
        inspect_experiment(exp, raw, output_dir=args.output_dir, seed=args.seed,
                           rounds=args.rounds, sweep_values=sweep_values,
                           methods=_parse_list(args.methods), smoke_test=args.smoke_test,
                           recover=args.recover)
        return

    if args.prepare_only:
        prepare_datasets(exp, raw, sweep_values=sweep_values,
                         methods=_parse_list(args.methods), smoke_test=args.smoke_test,
                         rounds=args.rounds)
        logger.info("Datasets prepared for %s. Exiting (--prepare-only).", exp.name)
        return

    run_experiment(
        exp, raw,
        output_dir=args.output_dir,
        seed=args.seed,
        rounds=args.rounds,
        sweep_values=sweep_values,
        methods=_parse_list(args.methods),
        smoke_test=args.smoke_test,
        fresh=args.fresh,
    )
    logger.info("Experiment finished. Results in: %s", exp_dir.resolve())


if __name__ == "__main__":
    main()
