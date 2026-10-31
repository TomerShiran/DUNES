from dataclasses import dataclass, field
from typing import Union, Optional, Dict, Any, List
from omegaconf import OmegaConf
import re


@dataclass
class SimulationCommands:
    create_data: bool
    train_model: bool
    evaluate_mode: bool
    save_model: bool
    save_dataset: bool
    plot_results: bool = False
    num_spectrum_plots: int = 1
    save_plots: bool = False


@dataclass
class SystemModelParams:
    M: Any  # Number of targets
    T: int  # Snapshots
    snr: Any  # in dB
    field_type: str  # only 'Far' is supported (kept: it is part of dataset/checkpoint names)
    signal_nature: str  # ['coherent', 'non-coherent']
    array_form: str  # ['ula', 'mra-4', 'mra-5', 'mra-6', 'mra-7', 'mra-8']
    N: Optional[int] = None  # Number of Antennas
    signal_type: str = "NarrowBand"  # only "NarrowBand" is supported (part of names)
    eta: float = 0.0
    bias: float = 0.0
    sv_noise_var: float = 0.0
    antenna_pattern: Optional[str] = None  # path to antenna pattern .txt file, or null to disable
    use_pattern_for_music: bool = True     # when antenna_pattern is set, use real pattern for physical-domain MUSIC
    doa_range: list = field(default_factory=lambda: (-60, 60))
    min_gap: int = 10
    noise_power: float = 1.0  # Physical noise variance σ²; signal power = SNR_linear × noise_power
    # Per-sample domain randomization for real-data fine-tuning (0 = off). Runtime
    # knobs like snr: not in the dataset filename, drawn from their own RNG stream,
    # so leaving them at 0 keeps every observation byte-identical.
    source_power_spread_db: float = 0.0  # per-source power p*10^(U(-s/2, s/2)/10)
    sv_gain_std_db: float = 0.0          # per-channel gain error, N(0, std) dB
    sv_phase_std_deg: float = 0.0        # per-channel phase error, N(0, std) deg
    sv_source_error_std: float = 0.0     # per element AND source: a_nm *= 1 + CN(0, std^2)
    # Reproducible on-the-fly generation. dataset_seed is baked into the saved
    # dataset so every model reusing it sees byte-identical observations. Tmax is
    # the snapshot count generated before truncation to T (must be >= any T used);
    # None -> defaults to T at creation time.
    dataset_seed: Optional[int] = 42
    Tmax: Optional[int] = None

    def __post_init__(self):
        self.M = normalize_range_param(self.M)
        self.snr = normalize_range_param(self.snr)
        self.doa_range = tuple(self.doa_range)
        for knob in ("source_power_spread_db", "sv_gain_std_db", "sv_phase_std_deg",
                     "sv_source_error_std"):
            if getattr(self, knob) < 0:
                raise ValueError(f"system_model.{knob} must be >= 0, got {getattr(self, knob)}")

        # if N wasn't specified in YAML, infer from array_form
        if self.N is None:
            # Match MRA: 'mra-7' → N = 7
            m_mra = re.match(r"^mra-(\d+)$", self.array_form)
            if m_mra:
                self.N = int(m_mra.group(1))

            else:
                # Match coprime: 'coprime_M_N' → N = M + N - 1
                m_coprime = re.match(r"^coprime_(\d+)_(\d+)$", self.array_form)
                if m_coprime:
                    p = int(m_coprime.group(1))
                    q = int(m_coprime.group(2))
                    self.N = p + q - 1

                else:
                    # No inference rule applies
                    raise ValueError(
                        f"Cannot infer N from array_form='{self.array_form}'. "
                        "Please specify 'N' explicitly in your config."
                    )


# NOTE: training.training_phases is a List[Dict[str, Any]] consumed as raw
# dicts by SimulationRunner.train_model_with_phases (run_simulation.py); per-
# phase keys: name, training_mode, epochs, learning_rate, weight_decay,
# scheduler, step_size, gamma (missing keys fall back to training.* defaults).


@dataclass
class EarlyStoppingParams:
    """Early-stopping controls for the training loop.

    Defaults reproduce the previously hard-coded behavior in
    ``src/training.py`` so every model that does not override them is
    unaffected. SRL disables early stopping so its OneCycle schedule runs the
    full configured epoch horizon.
    """
    enabled: bool = True
    patience: int = 15
    min_delta: float = 1e-4


@dataclass
class GradientClippingParams:
    """Gradient-norm clipping controls for the training loop.

    Defaults reproduce the previously hard-coded ``clip_grad_norm_(..., 1.0)``.
    ``max_norm`` is nullable; clipping is skipped when ``enabled`` is False.
    """
    enabled: bool = True
    max_norm: Optional[float] = 1.0


@dataclass
class OneCycleParams:
    """OneCycleLR shape parameters.

    Defaults match the previously hard-coded literals in
    ``TrainingParams.set_schedular``; ``cycle_momentum`` is intentionally not
    exposed (kept False) so optimizer momentum behavior is unchanged.
    """
    pct_start: float = 0.55
    div_factor: float = 100.0
    final_div_factor: float = 2000.0


@dataclass
class TrainingParams:
    samples_size: int
    train_test_ratio: float = 0.1
    # Optional load-time filter: keep only samples with M <= max_M. Applied as a
    # Subset view over the shared dataset file (the file itself is unchanged), so
    # e.g. a SORTE experiment can share a wider-M dataset with an ISSM sibling.
    max_M: Optional[int] = None
    epochs: int = 150
    batch_size: int = 256
    optimizer: str = "Adam"
    learning_rate: float = 0.001
    weight_decay: float = 1e-9
    step_size: int = 50
    gamma: float = 0.5
    scheduler: str = "StepLR"
    training_objective: str = "angle"
    training_phases: Optional[List[Dict[str, Any]]] = None  # For DUNES multi-phase training
    early_stopping: EarlyStoppingParams = field(default_factory=EarlyStoppingParams)
    gradient_clipping: GradientClippingParams = field(default_factory=GradientClippingParams)
    one_cycle: OneCycleParams = field(default_factory=OneCycleParams)


@dataclass
class EvaluationParams:
    criterion: list = field(default_factory=lambda: ["rmspe"])
    covariance_reconstruction: str = 'sample'
    subspace_methods: Optional[list] = field(default_factory=list)
    admm_iterations: Optional[list] = field(default_factory=list)
    eval_ssn_only: bool = False  # If True, evaluate SSN output with MUSIC on physical array (bypasses PC_DUNES)
    # Source-enumeration eval: estimator name ("sorte"/"issm"/"mdl"/"aic") enables the
    # confusion-matrix evaluation (learned covariance + classical reconstructor reference).
    # May be a LIST of names -- every estimator then scores the same reconstructed
    # covariances in one pass, so they are directly comparable (see
    # src/evaluation.py:resolve_enum_estimators).
    model_order_estimation: Optional[Any] = None  # str | List[str]
    # ISSM invariances at eval (L=1 detects up to U-2 sources). May be a LIST, which
    # expands "issm" into one entry per L, keyed `issm_l<L>`.
    issm_l_eval: Any = 2  # int | List[int]
    # If True, additionally run the DoA step with the ESTIMATED number of sources per
    # sample (eval only); RMSPE over Hungarian-matched min(K_hat, K) pairs.
    use_estimated_M: bool = False


@dataclass
class ModelConfig:
    model_type: str
    model_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ADMMCovarianceReconstructionParams:
    mu: float = 2.5e-3
    rho: float = 2


@dataclass
class SimulationConfig:
    system_model: SystemModelParams
    model: ModelConfig
    training: TrainingParams
    evaluation: EvaluationParams
    commands: SimulationCommands
    admm_params: ADMMCovarianceReconstructionParams


def load_simulation_config(path: str) -> SimulationConfig:
    base = OmegaConf.structured(SimulationConfig)
    yaml_cfg = OmegaConf.load(path)
    cfg = OmegaConf.merge(base, yaml_cfg)
    OmegaConf.resolve(cfg)
    return OmegaConf.to_object(cfg)  # Convert to regular nested dataclasses


def normalize_range_param(param: Union[int, float, list]) -> Union[int, float, tuple]:
    """
    Normalize a parameter that can be either a scalar or a range (list of two values).

    Args:
        param: A scalar value (int or float) or a list of two values representing a range.

    Returns:
        A scalar or a tuple representing a valid range.

    Raises:
        ValueError if the input is an invalid range.
    """
    if isinstance(param, list):
        if len(param) != 2:
            raise ValueError("Expected a list of two values to represent a range.")
        return tuple(param)
    elif isinstance(param, (int, float)):
        return param
    else:
        raise TypeError("Expected int, float, or list of two elements.")
