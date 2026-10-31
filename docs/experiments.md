# Experiments

Each paper experiment is one YAML under `src/config/experiments/`, run with
`run_experiment.py`. Results land in `outputs/<name>/`: a resumable `progress.json`, a
`summary.csv`, and one directory per trained model under `runs/`.

## Conventions

- **Smoke test:** add `--smoke-test --device cpu` to any command for a tiny run (500
  samples, 2 epochs per phase) saved in `outputs/<name>_smoke/`.
- **Resume:** finished cells are kept in `progress.json` and skipped, so after an
  interruption rerun the same command; `--status` lists finished / missing cells.
- **Seeds:** `--seed S` fixes the training seed (round `r` uses `S + r`), otherwise a
  random one is drawn and recorded. The data depend only on `dataset_seed`.
- **Parallel runs:** one experiment can be split over several processes, e.g. one per GPU
  or cluster job, that share `outputs/<name>/`, each taking some sweep points
  (`--sweep-index i`) or methods (`--methods A,B`); pin each process to a GPU with
  `--device cuda:k`. When they need the same dataset file,
  create it first with `--prepare-only` (see each section).
- **Results:** in `summary.csv`, `mean_loss` / `std_loss` are the RMSPE [rad] over rounds
  and `mean_acc` the source-enumeration accuracy. Rows flagged `UNRELIABLE` skipped >10% of
  their training steps.

The examples below use `C=src/config/experiments`.

## SNR sweep

SNR from -10 to 20 dB (7 points), T=500, non-coherent sources. Methods: PC-DUNES, DUNES,
SparseNet, SRL, SNCR-ADMM-500, SPA, SS-ESPRIT and the SNCR-CRB.

| YAML | array | M |
|---|---|---|
| `snr_sweep_mra7.yaml` | MRA-7 (N=7) | 10 |
| `snr_sweep_mra4.yaml` | MRA-4 (N=4) | 5 |

**Dataset note:** SNR is not part of the dataset file name, so all 7 points share one
file (and the T sweep of the same array uses it too). Create it before running points in
parallel:

```bash
python run_experiment.py --experiment $C/snr_sweep_mra7.yaml

# parallel: prepare the shared file once, then one process per SNR point
python run_experiment.py --experiment $C/snr_sweep_mra7.yaml --prepare-only
python run_experiment.py --experiment $C/snr_sweep_mra7.yaml --sweep-index 0   # ... up to 6
```

## Snapshot (T) sweep

T from 25 to 500 (8 points), SNR=10 dB; same methods as the SNR sweep. Observations are
generated with `Tmax=500` snapshots and truncated to each T.

| YAML | array | M |
|---|---|---|
| `T_sweep_mra7.yaml` | MRA-7 | 10 |
| `T_sweep_mra4.yaml` | MRA-4 | 5 |

**Dataset note:** all T points share one file, the same file as the SNR sweep of that
array. Create it once before running either sweep in parallel:

```bash
python run_experiment.py --experiment $C/T_sweep_mra7.yaml

# parallel: prepare the shared file once, then one process per T point
python run_experiment.py --experiment $C/T_sweep_mra7.yaml --prepare-only
python run_experiment.py --experiment $C/T_sweep_mra7.yaml --sweep-index 0   # ... up to 7
```

## Array-miscalibration (eta) sweep

`eta` is an additive per-sensor position error, uniform on `+/- eta*d`; each round draws
one error pattern that `eta` scales, so within a round a larger `eta` is the same array,
more miscalibrated. T=500, SNR=10 dB, 3 rounds.

| YAML | array | M | eta values |
|---|---|---|---|
| `eta_sweep_mra7.yaml` | MRA-7 | 10 | 0.05 ... 0.5 (10) |
| `eta_sweep_mra4.yaml` | MRA-4 | 5 | 0.05 ... 0.3 (6) |
| `eta_sweep_coprime35.yaml` | coprime (3,5), N=7 | 8 | 0 ... 0.3 (7) |

The coprime array has holes in its co-array (lags 8 and 11), so only methods that
reconstruct the full 13-lag aperture can resolve M=8. It uses `mu=2.5, rho=1` and 25 unfolded layers (see the YAML header).

**Dataset note:** `eta` is part of the file name, so every (eta, round) has its own file
and parallel processes over eta never share one. Only processes that split the *methods*
of the same eta (`--methods`) need a `--prepare-only` run first.

```bash
python run_experiment.py --experiment $C/eta_sweep_mra7.yaml

# parallel: one process per eta point, no preparation needed
python run_experiment.py --experiment $C/eta_sweep_mra7.yaml --sweep-index 0   # ... up to 9
```


## Source enumeration

Single-point experiments, T=500, SNR=10 dB, with `M` drawn per sample from the range. The
models also learn to estimate the number of sources, scored by the accuracy (`mean_acc`)
and confusion matrices (`runs/<...>/plots/`). Methods: PC-DUNES, DUNES, SNCR-500.

| YAML | array | M range | estimator |
|---|---|---|---|
| `source_enum_mra7_sorte.yaml` | MRA-7 | [1, 15] | SORTE |
| `source_enum_mra7_issm.yaml` | MRA-7 | [1, 16] | ISSM |
| `source_enum_mra4_sorte.yaml` | MRA-4 | [1, 4] | SORTE |
| `source_enum_mra4_issm.yaml` | MRA-4 | [1, 5] | ISSM |

**Dataset note:** the SORTE and ISSM experiments of one array share one dataset file.
Create it once before running both in parallel:

```bash
python run_experiment.py --experiment $C/source_enum_mra7_issm.yaml --prepare-only
python run_experiment.py --experiment $C/source_enum_mra7_sorte.yaml
python run_experiment.py --experiment $C/source_enum_mra7_issm.yaml
```

When splitting one experiment with `--methods`, keep `SNCR_500` in the same
process as `PC_DUNES`: as it is read from its evaluation.

## Measured antenna pattern

`antenna_pattern_mra4.yaml` sweeps the number of sources M from 1 to 6 on MRA-4 (T=500,
SNR=60 dB nominal; the measured element gain of about -40 to -48 dB brings the actual SNR
to around 15 dB). The data use the measured per-element gain and phase in `assets/arrays.txt`, while
the estimators assume the ideal array. Methods: PC-DUNES, DUNES (3-phase), SparseNet,
SNCR-500, SS-ESPRIT and SSN-SS-ESPRIT.

**Dataset note:** every M has its own dataset file, so processes over M can run in
parallel without `--prepare-only`.

```bash
python run_experiment.py --experiment $C/antenna_pattern_mra4.yaml
python run_experiment.py --experiment $C/antenna_pattern_mra4.yaml --sweep-index 0   # ... up to 5
```

## Pipeline check

`smoke.yaml` is not a paper experiment: a tiny MRA-7 eta sweep covering every runner feature
(multi-phase training, harvested rows, standalone baselines, a probe, resume) in a few
minutes on CPU.

```bash
python run_experiment.py --experiment $C/smoke.yaml --device cpu
```
