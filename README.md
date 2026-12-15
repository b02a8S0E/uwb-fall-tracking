# ABC 2027 UWB fall detection: submitted pipeline and paper analyses

Code of team Dopplergänger (Björn Friedrich and Andreas Hein, Carl von Ossietzky University
Oldenburg, Germany) for the 9th ABC Challenge and for the paper *Not Just Whether, but When:
Localising Falls in Continuous UWB Radar Streams of the 9th ABC Challenge* (International
Journal of Activity and Behavior Computing, to appear).

Contact: bjoern.friedrich@uni-oldenburg.de

Fall detection with start and end times in continuous UWB radar streams (three Novelda XeThru
X4M200 radars, 184 complex range bins each, 50 Hz).

## Result

**Submission file: [`submission/test_predictions.csv`](submission/test_predictions.csv)**
(99 predicted falls on `test_00` to `test_04`, official format, checked with the official
validator).

Ranking score (official evaluator, `--ignore-flagged`, mean event F1 at tIoU 0.1 / 0.3 / 0.5):

| data | score | F1 @ 0.1 / 0.3 / 0.5 | details |
|---|---|---|---|
| official validation streams | **0.854** | 0.938 / 0.891 / 0.734 | 57 of 67 falls detected, 4 false alarms |
| 6-fold leave-subjects-out CV on the training data | **0.836** | | pooled over all folds: 0.852 |

The validation streams were not used for training or for tuning.

**Declarations.**
- The LIARA source recordings (original corpora or any external copy) were not used. Only the
  official challenge package was used.
- Each test stream was processed independently. Features, model outputs, ensemble averaging
  and post-processing of a stream depend only on that stream and the fixed trained models.
- The models are non-causal: they see the whole stream, which the rules allow.

## Pipeline

```
CIR (3 radars x 184 I/Q bins, 50 Hz)
  -> preprocessing per radar          (magnitude, repeated frames interpolated, background removed)
  -> 153 window features every 0.2 s
  -> 3 x LightGBM  +  3 x bidirectional LSTM   (seeds 0, 1, 2)
  -> mean of the 6 fall-probability curves
  -> post-processing                  (smoothing, threshold, min duration, gap merging)
  -> fall intervals (t_start, t_end, score, t_alarm)
```

1. **Preprocessing** (`src/uwbfall/preprocess.py`, `features.py`). The 368 values per frame are
   184 I followed by 184 Q values, and the pipeline uses the magnitude of each range bin. Frames
   that exactly repeat the previous frame (dropped radar frames, about 26 %) are treated as
   missing and linearly interpolated. The static scene is removed by subtracting a centred
   10 s moving average per range bin.
2. **Per-frame signals** per radar:
   - residual energy;
   - energy-weighted mean range bin (centroid) and its spread;
   - frame-to-frame change of the magnitude.
3. **Window features** (`features.py`), one row every 0.2 s:
   - For centred windows of 1, 2 and 4 s, per radar: log energy mean / max / std, energy change
     between the two halves, centroid mean and velocity, range spread, log frame change mean /
     max. Across radars: total energy, the largest radar share and the total frame change.
   - Motion context for 2, 4 and 8 s, per radar and summed over radars: median and 75th
     percentile of the frame change in the window before and the window after the step, and
     their ratio.

   That gives 153 features in total.
4. **Models**, each trained on the 13 official training streams with seeds 0, 1 and 2:
   - **LightGBM** (`baseline_a.py`, config `configs/mctx_c10_a.yaml`) predicts the fall
     probability of each 0.2 s step; the label is the ground truth at the window centre. It uses
     400 trees, 31 leaves, learning rate 0.05 and balanced class weights.
   - **Bidirectional LSTM** (`seq_a.py`, `models/seq_net.py`, config
     `configs/lstm_mctx_c10_a.yaml`) runs over the sequence of the same feature rows:
     - Input and network: standardised features (clipped to ±6) → linear 64 + LayerNorm +
       GELU → 2-layer BiLSTM (64 units per direction) → one logit per step.
     - Training: binary cross-entropy with the fall class weighted by the class ratio, AdamW
       (lr 0.002, cosine decay), 512 random 60 s crops per epoch. It stops early on the
       average precision of the last two training streams, which are held back from fitting.
     - Inference runs in 120 s chunks with 30 s context on both sides.
5. **Ensemble** (`ensemble.py`): the equal-weight mean of the six probability curves of a stream.
6. **Post-processing** (`postprocess.py`):
   - a 0.8 s moving average;
   - intervals where the curve is at least 0.6;
   - gaps shorter than 0.6 s merged;
   - intervals shorter than 1.0 s dropped.

   An interval's score is its highest smoothed probability, and `t_alarm` is its start.
7. **Tuning.** The post-processing settings were chosen by grid search with the official
   evaluator on 6 leave-subjects-out cross-validation folds. The folds are streams built from
   the training segments with the official generator logic (`scripts/prepare_folds.py`), and
   each fold holds out one fall subject and one ADL subject.

## Installation

Requirements: Python 3.11 and [uv](https://docs.astral.sh/uv/). A GPU is only needed to
retrain the LSTM in reasonable time; prediction runs on a CPU.

```bash
cd <repository folder>
uv venv --python 3.11 && source .venv/bin/activate
uv sync                      # numpy, scipy, scikit-learn, lightgbm, torch, lightning, h5py, pyyaml
```

Unzip the official challenge package into `data/raw/` (it must contain `streams/train`,
`streams/val`, `segments/`, `streams_events.csv`, `streams_composition.csv` and the official
code in `src/abc2027/`). Put the test streams in `data/raw/streams/test/stream_00.h5` …
`stream_04.h5`. The data is not part of this repository.

## Running

### Reproduce the submission from the trained models (CPU, a few minutes)

The six trained models are in `submission/models/`:
- LightGBM: `final_model.txt`;
- LSTM: `checkpoints/final/*.ckpt` and `feature_stats/final.json`.

Each folder also holds the run's configuration, CV-tuned post-processing and saved
probability curves.

```bash
# 1. Fall-probability curves of every model on the test streams (each stream on its own)
for run in submission/models/{mctx,lstm_mctx}_c10_a_s{0,1,2}; do
  uv run python scripts/predict_test.py --run "$run"
done

# 2. CV folds (needed to tune the ensemble's post-processing)
uv run python scripts/prepare_folds.py --config configs/prepare_folds.yaml

# 3. Ensemble: average the curves, tune post-processing on the CV folds, score the validation
#    streams and write the test predictions
uv run python scripts/ensemble_curves.py --config configs/ens_all6_c10_a.yaml --seed 0 \
    --results submission/models
```

Output: `submission/models/ens_all6_c10_a_s0/test_predictions.csv`. It is identical to
`submission/test_predictions.csv`, and the run logs the CV and validation scores above.

To predict other streams in the same format, put them in `data/raw/streams/test/` as
`stream_00.h5`, `stream_01.h5`, … and run the same commands.

### Retrain from scratch

```bash
uv run python scripts/prepare_folds.py --config configs/prepare_folds.yaml
for seed in 0 1 2; do
  uv run python scripts/train.py --config configs/mctx_c10_a.yaml --seed $seed       # LightGBM
  uv run python scripts/train.py --config configs/lstm_mctx_c10_a.yaml --seed $seed  # LSTM (GPU)
done
for run in results/{mctx,lstm_mctx}_c10_a_s{0,1,2}; do
  uv run python scripts/predict_test.py --run "$run"
done
uv run python scripts/ensemble_curves.py --config configs/ens_all6_c10_a.yaml --seed 0
```

`train.py` runs the 6-fold CV and then trains the final model on the official training streams
(`results/<run>/`). The final predictions are written to
`results/ens_all6_c10_a_s0/test_predictions.csv`. LightGBM is deterministic for a given seed,
and retraining reproduces the LightGBM members exactly. LSTM training on a GPU is not
deterministic, so retraining does not reproduce the LSTM members: a rerun of the three LSTM
seeds scored 0.790 instead of 0.809 in pooled CV, and an ensemble with the rerun LSTMs 0.835
instead of 0.852 in pooled CV and 0.842 instead of 0.854 on validation (see the paper).
The published models reproduce the submitted test predictions exactly. One LSTM seed takes
about 8 minutes on an NVIDIA A100.

On macOS, LightGBM and PyTorch must not share a process during training: run one model per
`train.py` call, as above. `predict_test.py` handles this itself.

## Paper analyses

These commands reproduce the analyses of the paper beyond the submission. They need the
challenge package in `data/raw/` and the CV folds (`scripts/prepare_folds.py`, see above).
First copy the six published models into `results/` and rebuild the submitted ensemble there
(same scores as above; it also writes the pooled CV predictions that the join-gap analysis reads):

```bash
mkdir -p results && cp -R submission/models/. results/
uv run python scripts/ensemble_curves.py --config configs/ens_all6_c10_a.yaml --seed 0
```

### Ensemble versus its members (fold bootstrap)

Per CV fold, the mean over each side's seeds; 10,000 bootstrap resamples of the six folds:

```bash
uv run python - <<'EOF'
from uwbfall.compare import collect, fold_mean_diff

ensemble = collect("submission/ensemble", "ens_all6_c10_a", [0])
for member in ("mctx_c10_a", "lstm_mctx_c10_a"):
    runs = collect("submission/models", member, [0, 1, 2])
    diff = fold_mean_diff(ensemble, runs, n_boot=10000, seed=0)["fold_diff"]
    print(f"ensemble - {member}: {diff['mean']:+.3f} {[round(x, 3) for x in diff['ci95']]}")
EOF
# ensemble - mctx_c10_a: +0.050 [0.014, 0.085]
# ensemble - lstm_mctx_c10_a: +0.041 [0.009, 0.071]
```

### Ablations

Each ablation changes one setting of the submitted members (configs `configs/abl_*.yaml`, which
extend the submitted configs), and the ablated members are combined into an ensemble as before
(`configs/ens_abl_*.yaml`):

| config | change |
|---|---|
| `abl_nofill_mctx_c10_a`, `abl_nofill_lstm_mctx_c10_a` | repeated radar frames kept instead of interpolated |
| `abl_nomctx_c10_a`, `abl_nomctx_lstm_c10_a` | without the 60 motion-context features |
| `abl_lgbm_defaults_mctx_c10_a` | LightGBM library defaults instead of the hand-tuned parameters (balanced class weights kept) |
| `abl_repeat_only_a` | repeat-rate detector: LightGBM on the share and longest run of repeated frames only |
| `repro_lstm_mctx_c10_a`, `ens_repro_c10_a` | the submitted LSTM retrained unchanged, and the ensemble built from it: the reference for ablations whose LSTM members were retrained |
| `repro_mctx_c10_a` | the submitted LightGBM retrained unchanged (reproduces `mctx_c10_a` exactly) |

```bash
for seed in 0 1 2; do
  for cfg in abl_nofill_mctx_c10_a abl_nomctx_c10_a abl_lgbm_defaults_mctx_c10_a abl_repeat_only_a; do
    uv run python scripts/train.py --config configs/$cfg.yaml --seed $seed   # LightGBM (CPU)
  done
  for cfg in abl_nofill_lstm_mctx_c10_a abl_nomctx_lstm_c10_a repro_lstm_mctx_c10_a; do
    uv run python scripts/train.py --config configs/$cfg.yaml --seed $seed   # LSTM (GPU)
  done
done
for cfg in ens_abl_nofill_c10_a ens_abl_nomctx_c10_a ens_abl_lgbm_defaults_c10_a ens_repro_c10_a; do
  uv run python scripts/ensemble_curves.py --config configs/$cfg.yaml --seed 0
done
uv run python scripts/ablation_report.py --config configs/ablation_report.yaml
# -> results/ablation/ablation.md and ablation.json
```

The report gives pooled CV and validation scores and false alarms per hour for every row, the
fold bootstrap of each ablation against its reference (`configs/ablation_report.yaml`), and
the validation score that post-processing tuned on the validation streams would reach. Because
LSTM training on a GPU is not deterministic, retrained LSTM ablations will differ slightly from
the paper's numbers.

### Join-only reference detector

A detector that uses only the segment joins: it is given the true join times (`oracle`
variant; the `scene` variant finds joins from the signal), checks whether the static range
profile changes across a join, and places an interval of the median fall duration at the
median gap after it. Leave-subjects-out CV and train -> validation, like the models:

```bash
uv run python scripts/shortcut_baseline.py --config configs/shortcut.yaml
# -> results/shortcut_v1/  (oracle: CV 0.259, validation 0.217)
```

### Recall by join-to-onset gap

Recall of the falls at tIoU 0.3 by the time between the segment join and the fall onset, false
alarms per hour and the share of false alarms inside fall recordings, on the pooled CV
predictions:

```bash
uv run python scripts/join_cue_report.py --results results --runs ens_all6_c10_a --seeds 0
uv run python scripts/join_cue_report.py --predictions results/shortcut_v1/oracle_cv_predictions.csv
# ensemble:            0.88 / 0.89 / 0.89 / 0.67 for gaps 1-2 / 2-3 / 3-5 / >=5 s
# join-only detector:  0.19 / 0.42 / 0.27 / 0.00
```

### Tests

```bash
uv run pytest tests          # unit and integration tests (integration tests need data/raw)
```

## Where things are

| path | content |
|---|---|
| `submission/test_predictions.csv` | the submitted predictions |
| `submission/models/` | the six trained models with configs, scores and curves |
| `submission/ensemble/ens_all6_c10_a_s0/` | ensemble run: configuration, CV and validation scores |
| `configs/mctx_c10_a.yaml`, `configs/lstm_mctx_c10_a.yaml`, `configs/ens_all6_c10_a.yaml`, `configs/prepare_folds.yaml` | LightGBM, LSTM, ensemble and CV-fold settings |
| `configs/abl_*.yaml`, `configs/ens_abl_*.yaml`, `configs/repro_*.yaml`, `configs/ens_repro_c10_a.yaml`, `configs/ablation_report.yaml` | ablations and rerun references |
| `configs/shortcut.yaml` | join-only reference detector |
| `src/uwbfall/` | the pipeline (`io`, `preprocess`, `features`, `baseline_a`, `seq_a`, `models/seq_net`, `ensemble`, `postprocess`, `predict`, `evaluate`, `folds`, `synth`) and the analyses (`compare`, `ablation`, `shortcut`, `joincue`) |
| `scripts/` | `prepare_folds.py`, `train.py`, `predict_test.py`, `ensemble_curves.py`; analyses: `ablation_report.py`, `shortcut_baseline.py`, `join_cue_report.py` |

## Citation

If you use this code, please cite the paper:

Björn Friedrich and Andreas Hein. Not Just Whether, but When: Localising Falls in Continuous
UWB Radar Streams of the 9th ABC Challenge. International Journal of Activity and Behavior
Computing, to appear.
