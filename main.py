"""Entry point for running a DUNES simulation as a non-interactive job.

Example:
    python main.py --config src/config/PC_DUNES.yaml --output-dir outputs [--seed <int>] [--smoke-test]

All behaviour is driven by command-line arguments; no in-file editing needed.
See ``src/run_utils.py`` for the shared CLI/run-dir/logging helpers.
"""

from src.run_utils import (
    apply_smoke_overrides,
    build_arg_parser,
    log_environment,
    make_run_dir,
    resolve_device,
    save_config,
    save_metrics,
    set_headless_matplotlib,
    setup_logging,
)


def main():
    args = build_arg_parser().parse_args()

    # Set the matplotlib backend and compute device BEFORE importing modules
    # that bind them (matplotlib backend, src.utils.device).
    set_headless_matplotlib()
    device = resolve_device(args.device)

    run_dir = make_run_dir(args.output_dir, args.run_name)
    logger = setup_logging(run_dir)
    logger.info("Run directory: %s", run_dir)
    log_environment(logger, device=device)

    # Imports that may bind device/backend happen after the setup above.
    from run_simulation import SimulationRunner
    from src.config.simulation_config import load_simulation_config
    from src.utils import resolve_seed, set_unified_seed

    seed = resolve_seed(args.seed)
    set_unified_seed(seed)
    logger.info("Seed: %d%s", seed, "" if args.seed is not None else " (random; pass --seed to fix it)")
    (run_dir / "seed.txt").write_text(f"{seed}\n")

    logger.info("Loading config: %s", args.config)
    config = load_simulation_config(args.config)
    if args.smoke_test:
        apply_smoke_overrides(config)
        logger.info("Smoke test: %d samples, %d epochs per phase",
                    config.training.samples_size, config.training.epochs)
    saved_cfg = save_config(config, run_dir)
    logger.info("Saved resolved config to: %s", saved_cfg)

    runner = SimulationRunner(config, output_dir=run_dir)
    result = runner.run(
        pretrained_model_path=args.pretrained,
        start_phase=args.start_phase,
    )

    save_metrics(result, run_dir)
    logger.info("Done. Outputs in: %s", run_dir)


if __name__ == "__main__":
    main()
