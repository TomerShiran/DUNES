# AI-Aided Rapid DoA Recovery and Enumeration from Sparse Arrays

Sparse arrays enable resolving more sources than physical sensors, yet realizing this potential
requires reliable covariance reconstruction under challenging operating conditions.
In this work, we propose Deep UNfolded covariance Estimation and Source enumeration (DUNES), a learning-aided framework
for subspace-based direction of arrival (DoA) estimation from sparse arrays that jointly addresses three key bottlenecks:
estimation of the physical-array covariance from imperfect observations, reconstruction of the virtual-array covariance,
and identification of the number of impinging sources.
To obtain a robust physical covariance, we employ a neural surrogate-covariance estimator inspired by SubspaceNet,
mitigating the effects of array calibration mismatches.
The resulting covariance is mapped to the virtual array using a deep-unfolded architecture derived from structured
non-convex covariance reconstruction, providing fixed-depth inference while reducing sensitivity to manually tuned optimization parameters.
The complete pipeline is trained discriminatively to produce virtual covariances tailored for downstream subspace-based DoA recovery and reliable source enumeration using sparse-array model-order criteria.
Numerical experiments with minimum-redundancy and coprime arrays demonstrate that DUNES reliably resolves a large number
of sources and substantially improves robustness compared with model-based and learning-based benchmarks,
particularly under limited snapshots and calibration mismatches.


> **Citation:** to be added on publication.

## Installation

Python 3.10 with PyTorch 2.6 (CPU or CUDA).

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

or with conda: `conda env create -f environment.yml` (edit the CUDA tag inside first).

## Quick check

A tiny end-to-end run of the whole pipeline (training, every kind of baseline, results
table) in a few minutes on CPU:

```bash
python run_experiment.py --experiment src/config/experiments/smoke.yaml --device cpu
```

## Running

There are two entry points.

### Single runs: `main.py`

One model on one configuration. `src/config/` has one file per model, all with the paper's
common setting (MRA-7, M=10, T=500, SNR=10 dB, no miscalibration):

```bash
python main.py --config src/config/DUNES.yaml       
python main.py --config src/config/DUNES.yaml --smoke-test --device cpu --seed 0
```

Outputs go to `outputs/<timestamp>_.../` (`--output-dir` to change).

### Experiments: `run_experiment.py`

An experiment is one YAML under `src/config/experiments/`. It defines the scenario (array,
number of sources, SNR, snapshots), the dataset, an optional sweep over one parameter, the
number of rounds, and the methods to compare: learned models (built from presets in
`src/config/presets/`), classical baselines, and rows read from a learned model's
evaluation (e.g. the 500-iteration SNCR reconstruction and the CRB).

```bash
python run_experiment.py --experiment src/config/experiments/snr_sweep_mra7.yaml
```

| option | effect |
|---|---|
| `--device cpu\|cuda\|auto` | compute device (default `auto`) |
| `--seed N` | base process seed; round `r` uses `N + r`. Default: random per process (recorded) |
| `--smoke-test` | 500 samples, 2 epochs per phase, into `outputs/<name>_smoke/` |
| `--sweep-values a,b` / `--sweep-index i` | run only some sweep points (for parallel runs) |
| `--methods A,B` | run only some methods |
| `--rounds N` | run rounds `0..N-1` only |
| `--set key=value ...` | override YAML fields (OmegaConf dotlist) |
| `--prepare-only` | only create the dataset files |
| `--status` | print finished / missing cells, then exit |
| `--recover` | rebuild cells a crash dropped from `progress.json`, out of `runs/` |
| `--fresh` | start a new `progress.json` (the old one is kept as a backup) |
| `--output-dir DIR` | results root (default `outputs`) |

Results go to `outputs/<name>/`:

- `summary.csv`: one row per (sweep value, method). `mean_loss` / `std_loss` are the RMSPE
  in radians over rounds, `mean_acc` the source-enumeration accuracy where evaluated. A
  non-empty `flag` (`UNRELIABLE: ...`) means more than 10% of a training phase's optimizer
  steps were skipped; don't use that number.
- `progress.json`: every finished (sweep value, method, round) cell. Reruns skip finished
  cells, so an interrupted run resumes where it stopped.
- `runs/<run>/`: per trained model, its resolved `config.yaml`, `seed.txt`, checkpoints
  and `metrics/results.json`.

All methods at a sweep point use the same data: observations are generated on the fly from
a fixed `dataset_seed`, independent of the process seed.

**Per-experiment instructions** (what each paper experiment sweeps, its methods, commands
for single and parallel runs, and which runs can share a dataset): see
[`docs/experiments.md`](docs/experiments.md).
