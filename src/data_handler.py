"""Deterministic synthetic datasets and batching.

Based on Subspace-Net (D. H. Shmuel, 2021).

A dataset file stores only the labels (DoAs, number of sources); observations are
generated on the fly per sample index from ``dataset_seed`` (TimeSeriesDataset), so every
model that loads a file sees identical samples.

* create_dataset / load_datasets / read_data: create, load and read dataset files.
* set_dataset_filename: the dataset file name, keyed on the physical parameters and size.
* deterministic_split_generator: the fixed train/validation split of a dataset.
* MaxMSubset / apply_max_m_filter: load-time filter on the number of sources.
* SameLengthBatchSampler / collate_fn: batches with a single number of sources.
"""

# Imports
from copy import deepcopy

import torch
from tqdm import tqdm
from torch.utils.data import Dataset, Sampler, Subset
from pathlib import Path

import hashlib

from src.signal_creation import Samples
from src.config.simulation_config import SystemModelParams
import numpy as np
import warnings
from src.utils import resolve_param


# Seed-domain tags keep independent SeedSequence streams from overlapping:
# observation draws (per index), creation-time label draws, and the train/val
# split all derive from the same dataset_seed but never collide.
_OBS_DOMAIN = 0
_CREATION_DOMAIN = 1
_SPLIT_DOMAIN = 2
# 3 is the array-geometry stream (steering_vector_generator._GEOM_DOMAIN).
_AUG_DOMAIN = 4  # per-index domain-randomization draws (source power, channel errors)

# Stable dataset_uid per logical dataset so identical (dataset_seed, idx) across
# train/test/ssn files still produce different realizations.
_PHASE_UID = {"train": 0, "test": 1}


def phase_to_uid(phase: str) -> int:
    """Map a dataset phase name to a stable integer uid (no Python hash())."""
    if phase in _PHASE_UID:
        return _PHASE_UID[phase]
    # Stable, process-independent hash for any other phase name.
    return int.from_bytes(hashlib.blake2b((phase or "").encode(), digest_size=4).digest(), "big")


def deterministic_split_generator(dataset):
    """Torch Generator seeded from the dataset's persisted seed.

    Makes the train/val ``random_split`` identical across every model run that
    shares the same dataset (fair comparison, no cross-model partition drift).
    Returns ``None`` when the dataset carries no seed, so legacy datasets keep
    the previous non-deterministic split behaviour.
    """
    seed = getattr(dataset, "dataset_seed", None)
    if seed is None:
        return None
    uid = getattr(dataset, "dataset_uid", 0) or 0
    ss = np.random.SeedSequence([int(seed), int(uid), _SPLIT_DOMAIN])
    split_seed = int(ss.generate_state(1, dtype=np.uint32)[0])
    return torch.Generator().manual_seed(split_seed)


def create_dataset(
        samples_model: Samples,
        samples_size: int,
        save_datasets: bool = False,
        datasets_path: Path = None,
        phase: str = None,
        dataset_seed: int = None,
        Tmax: int = None,
):
    """
    Generates a synthetic dataset based on the specified parameters and model type.

    Args:
    -----
        system_model_params (SystemModelParams): an instance of SystemModelParams
        samples_size (float): The size of the dataset.
        save_datasets (bool, optional): Specifies whether to save the dataset. Defaults to False.
        datasets_path (Path, optional): The path for saving the dataset. Defaults to None.
        phase (str, optional): The phase of the dataset (test or training phase for CNN model). Defaults to None.
        dataset_seed (int, optional): Base seed persisted in the dataset. When set,
            the stored DOA/range labels and every on-the-fly observation become
            deterministic and identical across models that reuse this dataset.
            When None, falls back to the legacy global-RNG (non-deterministic) path.
        Tmax (int, optional): Snapshot count generated on the fly before truncation
            to the runtime T. Defaults to samples_model.params.T. Must be >= any
            runtime T the dataset will be materialized with.

    Returns:
    --------
        tuple: A tuple containing the desired dataset comprised of (X-samples, Y-labels).

    """
    labels, sources_num = [], []

    dataset_uid = phase_to_uid(phase)
    # Creation-time RNG (labels + M resolution) is reproducible per dataset,
    # on a stream distinct from the per-index observation stream.
    creation_rng = None
    if dataset_seed is not None:
        creation_rng = np.random.default_rng(
            np.random.SeedSequence([int(dataset_seed), int(dataset_uid), _CREATION_DOMAIN])
        )

    for _ in tqdm(range(samples_size), desc="Creating Base Dataset"):
        M = resolve_param(samples_model.params.M, rng=creation_rng)
        # Samples model creation
        samples_model.set_doa(None, M, rng=creation_rng)

        # Ground-truth creation (only labels stored; observations generated on-the-fly)
        Y = torch.tensor(samples_model.doa, dtype=torch.float32)

        labels.append(Y)
        sources_num.append(M)

    generic_dataset = TimeSeriesDataset(
        labels, sources_num, samples_model,
        dataset_seed=dataset_seed, dataset_uid=dataset_uid, Tmax=Tmax,
    )
    if save_datasets:
        generic_dataset_filename = f"Generic_DataSet" + set_dataset_filename(samples_model.params, samples_size)
        torch.save(obj=generic_dataset, f=datasets_path / phase / generic_dataset_filename)

    return generic_dataset


# def read_data(Data_path: str) -> torch.Tensor:
def read_data(path: str):
    """
    Reads data from a file specified by the given path.

    Args:
    -----
        path (str): The path to the data file.

    Returns:
    --------
        torch.Tensor: The loaded data.

    Raises:
    -------
        None

    Examples:
    ---------
        >>> path = "data.pt"
        >>> read_data(path)

    """
    assert isinstance(path, (str, Path))
    # weights_only=False: these are locally-generated dataset files (TimeSeriesDataset/Samples
    # objects containing numpy arrays), not external checkpoints, so full unpickling is safe.
    # PyTorch >=2.6 defaults torch.load to weights_only=True, which rejects the numpy internals
    # even with TimeSeriesDataset/Samples allow-listed via safe_globals.
    data = torch.load(path, weights_only=False)
    return data


def load_datasets(
        system_model_params: SystemModelParams,
        samples_size: int,
        datasets_path: Path,
        is_training: bool = False,
):
    """
    Load different datasets based on the specified parameters and phase.

    Args:
    -----
        system_model_params (SystemModelParams): an instance of SystemModelParams.
        samples_size (float): The size of the overall dataset.
        datasets_path (Path): The path to the datasets.
        is_training (bool): Specifies whether to load the training dataset.

    Returns:
    --------
        Dataset: The loaded dataset.

    """
    folder = 'train' if is_training else 'test'

    dataset_filename = f"Generic_DataSet" + set_dataset_filename(system_model_params, samples_size)
    file_name = datasets_path / folder / dataset_filename
    try:
       dataset = read_data(file_name)
       return dataset
    except Exception as e:
        raise Exception(
            f"load_datasets: Error when loading dataset from '{folder}' - dataset doesn't exist")


def set_dataset_filename(system_model_params: SystemModelParams, samples_size: float):
    """Returns the generic suffix of the datasets filename.

    Args:
    -----
        system_model_params (SystemModelParams): an instance of SystemModelParams.
        samples_size (float): The size of the overall dataset.

    Returns:
    --------
        str: Suffix dataset filename
    """
    M = system_model_params.M
    # Measured-pattern data must never share a file with ideal-array data.
    pattern_tag = "_real_pattern_v2" if system_model_params.antenna_pattern else ""
    suffix_filename = (
            f"_{system_model_params.field_type}_field_"
            f"{system_model_params.signal_type}_"
            + f"{system_model_params.signal_nature}_{samples_size}_M={M}_"
            + f"N={system_model_params.N}_array_geometry={system_model_params.array_form}_"
            + f"eta={system_model_params.eta}_sv_noise_var{system_model_params.sv_noise_var}_"
            + f"bias={system_model_params.bias}"
            + f"_seed={system_model_params.dataset_seed}"
            + pattern_tag
            # Version tag: deterministic-generation datasets (dataset_seed + Tmax
            # baked in). dataset_seed is now part of the filename so each round's
            # effective seed (base + round) maps to its own file -- rounds become
            # independent data + array-geometry realizations, still shared across
            # every method at that (sweep value, round). Bumping this forces a
            # one-time regeneration so new files are not confused with older ones.
            # _det3: additive per-sensor position error (p_i = a_i*d + delta_i),
            # one normalized draw per seed scaled by eta; _det2 files pickle the
            # old multiplicative a_i*(d + delta_i) geometry.
            + "_det3"
            + ".h5"
    )
    return suffix_filename


class TimeSeriesDataset(Dataset):
    def __init__(self, Y, M, samples_model, dataset_seed=None, dataset_uid=0,
                 Tmax=None, dataset_format_version=1):
        self.Y = Y
        self.M = M
        # Deep-copy so this dataset owns its generator state independently
        self.samples_model = deepcopy(samples_model)
        self.params = None
        # Reproducibility metadata (persisted in the pickle). dataset_seed is a
        # property of the DATASET FILE — every model that loads this file reads
        # the same seed and therefore sees byte-identical observations, no matter
        # what its own run seed is. Never override it from a model run.
        self.dataset_seed = dataset_seed
        self.dataset_uid = dataset_uid
        self.Tmax = Tmax if Tmax is not None else getattr(samples_model.params, "T", None)
        self.dataset_format_version = dataset_format_version

    def __setstate__(self, state):
        # Unpickling bypasses __init__; backfill defaults so datasets pickled
        # before deterministic generation still load and run (legacy path).
        self.__dict__.update(state)
        if not hasattr(self, "dataset_format_version"):
            self.dataset_format_version = 0
        if not hasattr(self, "dataset_seed"):
            self.dataset_seed = None
        if not hasattr(self, "dataset_uid"):
            self.dataset_uid = None
        if not hasattr(self, "Tmax"):
            self.Tmax = getattr(getattr(self, "samples_model", None), "params", None)
            self.Tmax = getattr(self.Tmax, "T", None) if self.Tmax is not None else None

    def __len__(self):
        return len(self.Y)

    def materialize(self, params: SystemModelParams):
        """Sets the system model params used for on-the-fly observation generation."""
        Tmax = getattr(self, "Tmax", None)
        if Tmax is not None and params.T > Tmax:
            raise ValueError(
                f"Requested T={params.T} exceeds the dataset's Tmax={Tmax}. "
                f"Regenerate the dataset with a larger Tmax to support this snapshot count."
            )
        self.params = params

    def clear_materialization(self):
        """No-op — kept for API compatibility."""
        pass

    def _get_single_item_on_the_fly(self, idx):
        if self.params is None:
            raise ValueError("System model parameters are not set. Call materialize() first.")

        M = self.M[idx]
        Y_i = self.Y[idx]

        # Reconstruct the DOAs from the stored labels
        self.samples_model.doa = Y_i.numpy()

        # Per-index generator: keyed on the ORIGINAL dataset index (Subset maps
        # local->original before calling us), NOT on the DOA content, so two
        # indices with identical DOAs still get different realizations, and the
        # result is independent of batch size / shuffling / workers / epoch.
        # Excludes SNR and T so the same dataset serves every SNR/T.
        dataset_seed = getattr(self, "dataset_seed", None)
        if dataset_seed is not None:
            ss = np.random.SeedSequence(
                [int(dataset_seed), int(getattr(self, "dataset_uid", 0)), _OBS_DOMAIN, int(idx)]
            )
            rng = np.random.default_rng(ss)
        else:
            rng = None  # legacy: non-deterministic global-RNG path

        # Field convention: σ² is fixed (noise_power), signal power p = SNR_linear × σ²
        # Draw order is fixed as (SNR ->) signal -> noise -> steering for byte-identity.
        noise_power = self.params.noise_power
        snr_db = resolve_param(self.params.snr, rng=rng)
        snr_linear = 10 ** (snr_db / 10)
        signal_power = snr_linear * noise_power

        # Generate at Tmax then truncate to the runtime T, so a shorter-T request
        # is a byte-prefix of a longer-T one for the same index.
        Tmax = getattr(self, "Tmax", None)
        n_snapshots = Tmax if Tmax is not None else self.params.T

        # Domain randomization (real-data fine-tuning). Drawn from a separate stream
        # and only when a knob is on, so the main draws above stay byte-identical.
        spread_db = getattr(self.params, "source_power_spread_db", 0.0)
        gain_std_db = getattr(self.params, "sv_gain_std_db", 0.0)
        phase_std_deg = getattr(self.params, "sv_phase_std_deg", 0.0)
        source_err_std = getattr(self.params, "sv_source_error_std", 0.0)
        aug_rng = None
        if spread_db or gain_std_db or phase_std_deg or source_err_std:
            if self.params.signal_nature != "non-coherent":
                raise ValueError("source_power_spread_db / sv_gain_std_db / sv_phase_std_deg / "
                                 "sv_source_error_std support only non-coherent signals")
            if dataset_seed is not None:
                aug_rng = np.random.default_rng(np.random.SeedSequence(
                    [int(dataset_seed), int(getattr(self, "dataset_uid", 0)), _AUG_DOMAIN, int(idx)]))
            else:
                aug_rng = np.random.default_rng()
        if spread_db:
            offsets_db = aug_rng.uniform(-spread_db / 2, spread_db / 2, size=(M, 1))
            signal_power = signal_power * 10 ** (offsets_db / 10)  # (M, 1), broadcast per source
        steering_error = None
        if source_err_std:
            # Angle-dependent array-model error: an independent relative complex error
            # per element and source (std 0.1 ~ a -20 dB residual eigenvalue).
            N_el = self.params.N
            steering_error = 1 + source_err_std * (
                aug_rng.standard_normal((N_el, M)) + 1j * aug_rng.standard_normal((N_el, M))) / np.sqrt(2)

        clean_obs, noise = self.samples_model.samples_creation(
            noise_mean=0, noise_variance=noise_power,
            signal_mean=0, signal_variance=signal_power,
            source_number=M, rng=rng, n_snapshots=n_snapshots,
            steering_error=steering_error,
        )
        if gain_std_db or phase_std_deg:
            # Per-channel complex gain error on the array response, common to every
            # source of the sample: diag(g) A s == (diag(g) A) s.
            N = clean_obs.shape[0]
            gain = 10 ** (aug_rng.normal(0.0, gain_std_db, size=N) / 20)
            phase = np.deg2rad(aug_rng.normal(0.0, phase_std_deg, size=N))
            clean_obs = (gain * np.exp(1j * phase))[:, None] * clean_obs

        clean_observation = torch.tensor(clean_obs, dtype=torch.complex128)
        noise_tensor = torch.tensor(noise, dtype=torch.complex128)

        num_snapshots = self.params.T
        clean_observation = clean_observation[:, :num_snapshots]
        noise_tensor = noise_tensor[:, :num_snapshots]

        return clean_observation + noise_tensor, M, Y_i

    def __getitem__(self, idx):
        return self._get_single_item_on_the_fly(idx)

    def get_metadata(self, idx):
        return self.M[idx], self.Y[idx]


class MaxMSubset(Subset):
    """View of a TimeSeriesDataset keeping only samples with M <= max_M.

    Subclass of Subset so SameLengthBatchSampler's isinstance check and index
    remapping keep working; keeps the ORIGINAL indices, so the per-index
    observation RNG (and therefore byte-identity with the unfiltered shared
    dataset file) is unchanged. Forwards the TimeSeriesDataset API used by
    the runner and the deterministic train/val split.
    """

    def __init__(self, dataset, max_M: int):
        indices = [i for i in range(len(dataset)) if dataset.get_metadata(i)[0] <= max_M]
        super().__init__(dataset, indices)
        self.max_M = max_M
        # deterministic_split_generator reads these off the dataset object.
        self.dataset_seed = getattr(dataset, "dataset_seed", None)
        self.dataset_uid = getattr(dataset, "dataset_uid", 0)

    def get_metadata(self, idx):
        return self.dataset.get_metadata(self.indices[idx])

    def materialize(self, params):
        self.dataset.materialize(params)

    def clear_materialization(self):
        self.dataset.clear_materialization()


def apply_max_m_filter(dataset, max_M):
    """Wrap ``dataset`` in a MaxMSubset when ``max_M`` is set; no-op otherwise."""
    if dataset is None or max_M is None:
        return dataset
    return MaxMSubset(dataset, max_M)


def collate_fn(batch):
    """
    Collate function for the dataset loader.
    Args:
        batch:  list of tuples, each tuple contains the time series, the number of sources and the labels.

    Returns:


    """
    time_series, source_num, labels = zip(*batch)

    # Find the maximum length in this batch
    max_length = max([lb.size(0) for lb in labels])

    # Pad labels and create masks
    padded_labels = torch.zeros(len(batch), max_length, dtype=torch.float32)

    for i, lb in enumerate(labels):
        length = lb.size(0)
        lb = torch.cat((lb, torch.zeros(max_length - length, dtype=torch.long)))
        padded_labels[i] = lb

    # Stack labels
    time_series = torch.stack(time_series).squeeze()
    sources_num = torch.tensor(source_num)

    return time_series, sources_num, padded_labels


class SameLengthBatchSampler(Sampler):
    def __init__(self, data_source, batch_size, shuffle=True):
        super().__init__()
        self.data_source = data_source
        self.batch_size = batch_size
        self.shuffle = shuffle

        self.batches = self._create_batches()

    def _create_batches(self):
        length_to_indices = {}

        # Check if the data_source is a Subset (from random_split) or the original Dataset
        is_subset = isinstance(self.data_source, Subset)
        dataset_to_query = self.data_source.dataset if is_subset else self.data_source

        for idx in range(len(self.data_source)):
            original_idx = self.data_source.indices[idx] if is_subset else idx

            source_num, _ = dataset_to_query.get_metadata(original_idx)
            if source_num not in length_to_indices:
                length_to_indices[source_num] = []
            length_to_indices[source_num].append(idx)

        # check that there is not bais in the labels
        max_length = 0
        min_length = np.inf
        for indices in length_to_indices.values():
            if len(indices) > max_length:
                max_length = len(indices)
            if len(indices) < min_length:
                min_length = len(indices)
        if max_length * 0.4 > min_length:
            warnings.warn("SameLengthBatchSampler: unbalanced number-of-sources buckets "
                          f"(largest {max_length}, smallest {min_length} samples)")

        batches = []
        for indices in length_to_indices.values():
            for i in range(0, len(indices), self.batch_size):
                batches.append(indices[i:i + self.batch_size])
        if self.shuffle:
            # Shuffle the batches
            np.random.shuffle(batches)
            # shuffle the indices in each batch
            for batch in batches:
                np.random.shuffle(batch)
        return batches

    def __iter__(self):
        for batch in self.batches:
            yield batch

    def __len__(self):
        return len(self.batches)
