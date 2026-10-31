from pathlib import Path
from dataclasses import asdict
import time

import torch
import matplotlib.pyplot as plt
from torch.utils.data import random_split

from src.config.simulation_config import SimulationConfig
from src.system_model import SystemModel
from src.models import ModelGenerator
from src.signal_creation import Samples
from src.training import TrainingParams, train, train_model, plot_learning_curve
from src.evaluation import evaluate
from src.data_handler import (create_dataset, load_datasets, SameLengthBatchSampler, collate_fn,
                              deterministic_split_generator, apply_max_m_filter)
from src.metrics.criterions import set_criterions
from src.steering_vector_generator import SteeringVectorGenerator
from src.run_utils import DATASETS_PATH, save_plot


class SimulationRunner:
    def __init__(self, config: SimulationConfig, output_dir=None):
        self.config = config
        self.base_path = Path(__file__).parent / "data"
        # Per-run directory for checkpoints/plots/logs; datasets stay shared
        # under DATASETS_PATH so they are reused across jobs (not regenerated).
        self.output_dir = Path(output_dir) if output_dir is not None else self.base_path
        self.paths = self._init_paths()
        # Telemetry populated by _run_single_simulation for experiment result rows
        # (train/eval wall-clock, optimizer steps, completed/best epoch). Left as an
        # empty dict when no training happens (e.g. eval-only from a checkpoint).
        self.last_train_meta = {}
        self.last_run_meta = {}


    def _init_paths(self):
        paths = {
            # Shared, reused across runs:
            "datasets": DATASETS_PATH,
            # Per-run outputs:
            "saving": self.output_dir / "checkpoints",
            "simulations": self.output_dir / "simulations"
        }
        for p in [paths["datasets"] / "train", paths["datasets"] / "test",
                  paths["saving"] / "final_models"]:
            p.mkdir(parents=True, exist_ok=True)
        return paths

    def train_model(self, model_gen, train_dataset):
        config = self.config
        simulation_parameters = (
            TrainingParams()
            .set_training_objective(config.training.training_objective)
            .set_batch_size(config.training.batch_size)
            .set_epochs(config.training.epochs)
            .set_model(model_gen=model_gen)
            .set_optimizer(config.training.optimizer,
                           config.training.learning_rate,
                           config.training.weight_decay)
            .set_training_controls(
                early_stopping=getattr(config.training, "early_stopping", None),
                gradient_clipping=getattr(config.training, "gradient_clipping", None),
                one_cycle=getattr(config.training, "one_cycle", None))
            .set_training_dataset(train_dataset))

        total_steps = config.training.epochs * len(simulation_parameters.train_dataset)
        simulation_parameters.set_schedular(
            config.training.scheduler,
            config.training.step_size,
            config.training.gamma,
            total_steps
        )

        model, _, _, train_res = train(
            training_parameters=simulation_parameters,
            saving_path=self.paths["saving"],
            save_figures=config.commands.save_plots,
            plot_curves=config.commands.plot_results
        )
        self.last_train_meta = {
            "train_time_s": train_res.get("train_time_s"),
            "optimizer_steps": train_res.get("optimizer_steps"),
            "skipped_steps": train_res.get("skipped_steps"),
            "completed_epochs": train_res.get("completed_epochs"),
            "best_epoch": train_res.get("best_epoch"),
        }

        if config.commands.save_model:
            torch.save(model.state_dict(),
                       self.paths["saving"] / "final_models" / model.get_model_file_name())

        return model

    def evaluate_model(self, model, system_model, test_dataset):
        config = self.config
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            collate_fn=collate_fn,
            batch_sampler=SameLengthBatchSampler(test_dataset, batch_size=128),
            shuffle=False,
            pin_memory=True,
        )

        criterions = set_criterions(
            config.evaluation.criterion,
            system_model.array,
        )

        return evaluate(
            generic_test_dataset=test_loader,
            criterions=criterions,
            system_model=system_model,
            subspace_methods=config.evaluation.subspace_methods,
            model_tmp=model,
            cov_recon_method=config.evaluation.covariance_reconstruction,
            cov_recon_params=asdict(config.admm_params),
            admm_iterations=config.evaluation.admm_iterations,
            eval_ssn_only=config.evaluation.eval_ssn_only,
            plot_results=config.commands.plot_results,
            num_spectrum_plots=config.commands.num_spectrum_plots,
            model_order_estimation=config.evaluation.model_order_estimation,
            issm_l_eval=config.evaluation.issm_l_eval,
            use_estimated_M=config.evaluation.use_estimated_M,
            plots_dir=self.output_dir / "plots",
        )

    def get_dataset(self, create_data, samples_model):
        config = self.config
        train_dataset = None
        test_dataset = None

        if create_data:
            print("creating dataset...")
            if config.commands.train_model:
                train_dataset = create_dataset(
                    samples_model, config.training.samples_size, config.commands.save_dataset,
                    self.paths["datasets"], phase="train",
                    dataset_seed=config.system_model.dataset_seed,
                    Tmax=config.system_model.Tmax,
                )

            if config.commands.evaluate_mode:
                test_dataset = create_dataset(
                    samples_model, int(config.training.train_test_ratio * config.training.samples_size),
                    config.commands.save_dataset,
                    self.paths["datasets"], phase="test",
                    dataset_seed=config.system_model.dataset_seed,
                    Tmax=config.system_model.Tmax,
                )
        else:
            print("Loading dataset...")
            if config.commands.train_model:
                train_dataset = load_datasets(
                    config.system_model,
                    config.training.samples_size,
                    self.paths["datasets"],
                    is_training=True
                )

            if config.commands.evaluate_mode:
                test_dataset = load_datasets(
                    config.system_model,
                    int(config.training.train_test_ratio * config.training.samples_size),
                    self.paths["datasets"],
                    is_training=False
                )
        # Optional load-time filter (dataset.max_M): e.g. SORTE experiments share a
        # wider-range dataset file with their ISSM sibling but must not see M above
        # the estimator's structural limit.
        max_M = getattr(config.training, "max_M", None)
        train_dataset = apply_max_m_filter(train_dataset, max_M)
        test_dataset = apply_max_m_filter(test_dataset, max_M)
        return train_dataset, test_dataset

    def _run_single_simulation(self, create_data, pretrained_model_path=None, start_phase=0):
        config = self.config

        system_model = SystemModel(config.system_model)
        model_gen = (
            ModelGenerator()
            .set_model_type(config.model.model_type)
            .set_system_model(system_model)
            .set_model_params(config.model.model_params)
            .set_model()
        )
        samples_model = Samples(config.system_model)
        train_dataset, test_dataset = self.get_dataset(create_data, samples_model)

        model = None
        if config.commands.train_model:
            train_dataset.materialize(config.system_model)

            # Load pretrained model weights if a checkpoint path is provided
            if pretrained_model_path is not None:
                from src.utils import device
                print(f"Loading pretrained model from: {pretrained_model_path}")
                state_dict = torch.load(pretrained_model_path, map_location=device)
                model_gen.model.load_state_dict(state_dict)
                print("Pretrained weights loaded successfully.")

            if getattr(config.training, "training_phases", None):
                # DUNES multi-phase training
                model = self.train_model_with_phases(
                    model_gen, train_dataset,
                    start_phase=start_phase,
                )
            else:
                model = self.train_model(model_gen, train_dataset)

        # If no training was done but a pretrained path is provided, load it for evaluation
        if model is None and pretrained_model_path is not None:
            from src.utils import device
            print(f"Loading model for evaluation from: {pretrained_model_path}")
            state_dict = torch.load(pretrained_model_path, map_location=device)
            model_gen.model.load_state_dict(state_dict)
            model = model_gen.model.to(device)
            print("Model loaded successfully.")

        result = None
        eval_time_s = None
        if config.commands.evaluate_mode:
            # Rebuild the SystemModel (fresh steering-vector singleton) for evaluation
            SteeringVectorGenerator.reset_instance()
            system_model_eval = SystemModel(config.system_model)

            test_dataset.clear_materialization()
            test_dataset.materialize(config.system_model)

            eval_start = time.time()
            result = self.evaluate_model(model, system_model_eval, test_dataset)
            eval_time_s = time.time() - eval_start

        SteeringVectorGenerator.reset_instance()

        self.last_run_meta = {**self.last_train_meta, "eval_time_s": eval_time_s}
        return result

    def train_model_with_phases(self, model_gen, train_dataset, start_phase=0):
        """
        Multi-phase training for DUNES:
          - Each phase has its own training_mode, learning_rate, scheduler, etc.
          - Designed for DUNES training pipeline

        Args:
            model_gen: Model generator
            train_dataset: Training dataset (split once into train/validation for all phases)
            start_phase: Index of the first phase to train (0-indexed). Phases before
                         this index are skipped (useful when resuming from a pretrained checkpoint).
        """
        config = self.config
        phases = config.training.training_phases

        if not phases:
            return self.train_model(model_gen, train_dataset)

        first_active_phase = phases[start_phase] if start_phase < len(phases) else phases[0]

        # Split the dataset ONCE so every phase sees the same train/val partition
        # (prevents data leakage between phases)
        train_subset, valid_subset = self._split_dataset(train_dataset)

        # Build TrainingParams ONCE. Its set_dataloaders() batches are replaced in every
        # phase, but building them draws one global np.random shuffle that every later
        # batch order depends on, so it must stay (removing it changes the results).
        simulation_parameters = (
            TrainingParams()
            .set_training_objective(config.training.training_objective)
            .set_batch_size(config.training.batch_size)
            .set_epochs(first_active_phase["epochs"])
            .set_model(model_gen=model_gen)
            .set_optimizer(config.training.optimizer,
                           first_active_phase.get("learning_rate", config.training.learning_rate),
                           first_active_phase.get("weight_decay", config.training.weight_decay))
            .set_dataloaders(train_subset, valid_subset)
        )

        epoch_offset = 0
        phase_meta = []

        if start_phase > 0:
            print(f"\nSkipping phases 0-{start_phase - 1} (resuming from pretrained checkpoint)")

        for phase_idx, phase in enumerate(phases):
            if phase_idx < start_phase:
                skipped_name = phase.get("name", f"phase_{phase_idx}")
                print(f"  Skipping phase {phase_idx + 1}/{len(phases)}: {skipped_name}")
                epoch_offset += int(phase["epochs"])
                continue

            phase_name = phase.get("name", f"phase_{phase_idx}")
            training_mode = phase.get("training_mode", "combined")
            phase_epochs = int(phase["epochs"])
            phase_lr = float(phase.get("learning_rate", config.training.learning_rate))
            phase_wd = float(phase.get("weight_decay", config.training.weight_decay))
            phase_scheduler = phase.get("scheduler", config.training.scheduler)
            phase_step_size = int(phase.get("step_size", config.training.step_size))
            phase_gamma = float(phase.get("gamma", config.training.gamma))

            print(f"\n{'=' * 50}")
            print(f"Training Phase {phase_idx + 1}/{len(phases)}: {phase_name}")
            print(f"  Mode: {training_mode}, Epochs: {phase_epochs}, LR: {phase_lr:.2e}")
            print(f"{'=' * 50}\n")

            # Set training mode on model
            if hasattr(simulation_parameters.model, "set_training_mode"):
                simulation_parameters.model.set_training_mode(training_mode)

            # Update training parameters for this phase
            simulation_parameters.set_epochs(phase_epochs)
            simulation_parameters.epoch_offset = epoch_offset

            # Update DataLoaders using the pre-split subsets (no re-splitting)
            simulation_parameters.set_dataloaders(train_subset, valid_subset)

            # Create a fresh optimizer with only trainable params to avoid
            # stale Adam momentum/second-moment from previous phases
            trainable_params = [p for p in simulation_parameters.model.parameters() if p.requires_grad]
            optimizer_cls = type(simulation_parameters.optimizer)
            simulation_parameters.optimizer = optimizer_cls(
                trainable_params, lr=phase_lr, weight_decay=phase_wd
            )

            # Set scheduler for this phase
            total_steps = phase_epochs * len(simulation_parameters.train_dataset)
            simulation_parameters.set_schedular(
                phase_scheduler,
                phase_step_size,
                phase_gamma,
                total_steps
            )

            # Train this phase
            train_res = train_model(simulation_parameters, checkpoint_path=self.paths["saving"])
            simulation_parameters.model = train_res["model"]
            phase_meta.append({
                "name": phase_name,
                "training_mode": training_mode,
                "train_time_s": train_res.get("train_time_s"),
                "optimizer_steps": train_res.get("optimizer_steps"),
                "skipped_steps": train_res.get("skipped_steps"),
                "completed_epochs": train_res.get("completed_epochs"),
                "best_epoch": train_res.get("best_epoch"),
            })

            # Plot this phase's results
            if config.commands.plot_results:
                phase_train_losses = train_res.get("loss_train_list", [])
                phase_valid_losses = train_res.get("loss_valid_list", [])

                if phase_train_losses and phase_valid_losses:
                    # Reset epoch numbering to 1 for each phase
                    epoch_list = list(range(1, len(phase_valid_losses) + 1))
                    fig_phase = plot_learning_curve(
                        epoch_list, phase_train_losses, phase_valid_losses,
                        model_name=f"{simulation_parameters.model._get_name()} - {phase_name}"
                    )

                    if config.commands.save_plots:
                        phase_suffix = f"_phase{phase_idx+1}_{phase_name.replace(' ', '_')}"
                        save_plot(fig_phase, simulation_parameters.model,
                                  self.paths["saving"], suffix=phase_suffix)

                    plt.close(fig_phase)

            epoch_offset += phase_epochs

        # Run totals for the result row, plus the per-phase breakdown (a phase that
        # took no optimizer step is visible here). best_epoch is the final phase's.
        def total(key):
            return sum(p[key] for p in phase_meta) if phase_meta else None
        self.last_train_meta = {
            "train_time_s": total("train_time_s"),
            "optimizer_steps": total("optimizer_steps"),
            "skipped_steps": total("skipped_steps"),
            "completed_epochs": total("completed_epochs"),
            "best_epoch": phase_meta[-1]["best_epoch"] if phase_meta else None,
            "phases": phase_meta,
        }

        model = simulation_parameters.model

        if config.commands.save_model:
            torch.save(model.state_dict(),
                       self.paths["saving"] / "final_models" / model.get_model_file_name())

        return model

    @staticmethod
    def _split_dataset(ds):
        """Split the dataset into train/validation ONCE (shared by all training phases)."""
        train_size = int(0.9 * len(ds))
        valid_size = len(ds) - train_size
        # Deterministic per-dataset split (shared across all model runs);
        # None generator for legacy seedless datasets keeps old behaviour.
        train_subset, valid_subset = random_split(
            ds, [train_size, valid_size],
            generator=deterministic_split_generator(ds),
        )
        return train_subset, valid_subset

    def run(self, pretrained_model_path=None, start_phase=0):
        return self._run_single_simulation(
            self.config.commands.create_data,
            pretrained_model_path=pretrained_model_path,
            start_phase=start_phase,
        )
