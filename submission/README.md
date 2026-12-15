# ABC 2027 UWB fall detection: test submission

Contact: bjoern.friedrich@uni-oldenburg.de

## The submitted file

**`submission/test_predictions.csv`**: 99 predicted falls on the five test streams
(`test_00` to `test_04`), in the official format `stream_id,t_start,t_end,score,t_alarm`.
It passed the official validator (`abc2027.evaluate`, via `scripts/predict_test.py` /
`scripts/ensemble_curves.py`). Provenance: `submission/test_predict.json`.

Declarations required by README v1.1 (both hold for this file):

- The LIARA source recordings (original corpora or any external copy) were **not** used for
  training or inference. Only the official challenge package was used, including its
  `segments/` folder for the cross-validation folds.
- **Each test stream was processed independently.** Features, model outputs, ensemble
  averaging and post-processing of a stream depend only on that stream's CIR and the fixed
  models. Nothing was matched, compared or aligned within or across test streams or against
  train/val segments. Non-causal processing of a whole stream (bidirectional LSTM, centred
  windows) is allowed by README v1.1.

## The model

`ens_all6_c10_a`: the mean of six fall-probability curves, then post-processing.

| member | model |
|---|---|
| `mctx_c10_a_s0`, `_s1`, `_s2` | window features (153 per 0.2 s: 10 s centred background, 1/2/4 s windows, 2/4/8 s motion context) + LightGBM |
| `lstm_mctx_c10_a_s0`, `_s1`, `_s2` | the same features + a 2-layer bidirectional LSTM |

- Each member was trained on the 13 official training streams (seeds 0-2). The LSTM held back
  the last two training streams for early stopping. The validation streams were never used for
  training or for tuning post-processing; their scores served only to compare candidate models.
- Post-processing (smoothing 0.8 s, hysteresis threshold 0.6, minimum duration 1 s, merge
  gap 0.6 s) was tuned on the six leave-subjects-out CV folds only.
- Scores (official evaluator, `--ignore-flagged`, mean F1 at tIoU 0.1/0.3/0.5):
  CV fold mean 0.836 (pooled 0.852); validation 0.854 (F1 0.938 / 0.891 / 0.734; 57 hits,
  4 false alarms, 10 misses). The single models score CV 0.786 (LightGBM) and 0.795 (LSTM).
  The pipeline is described in the top-level `README.md`.

## Contents

```
submission/
  test_predictions.csv          # the submission
  test_predict.json             # members, weights, post-processing, commit, rows per stream
  ensemble/ens_all6_c10_a_s0/   # ensemble run: config, metrics (CV + val), val predictions
  models/<member>/              # the six final models, as scripts/train.py left them:
    config.yaml, metrics.json, run.json
    final_model.txt             # LightGBM members
    checkpoints/final/*.ckpt    # LSTM members, plus feature_stats/final.json
    curves/fold_*.npz, final.npz, test.npz   # CV holdout, val and test curves
```

## Reproduce

All commands run from the repository root with the official package unpacked in
`data/raw/` (test streams in `data/raw/streams/test/`). See the top-level `README.md` for setup.

**From the shipped models** (checked: the CSV comes out byte for byte):

```bash
# 1. Test curves of every member from its final model (one stream at a time).
for run in submission/models/{mctx,lstm_mctx}_c10_a_s[012]; do
  uv run python scripts/predict_test.py --run "$run"
done
# 2. Average, re-tune post-processing on the CV fold curves, score val, write the test CSV.
uv run python scripts/prepare_folds.py --config configs/prepare_folds.yaml   # CV fold data
uv run python scripts/ensemble_curves.py --config configs/ens_all6_c10_a.yaml --seed 0 \
    --results submission/models
# -> submission/models/ens_all6_c10_a_s0/test_predictions.csv
```

**From scratch** (retrains everything; the LSTM ran on an A100, LightGBM on CPU):

```bash
uv run python scripts/prepare_folds.py --config configs/prepare_folds.yaml
for seed in 0 1 2; do
  uv run python scripts/train.py --config configs/mctx_c10_a.yaml --seed $seed
  uv run python scripts/train.py --config configs/lstm_mctx_c10_a.yaml --seed $seed
done
for run in results/mctx_c10_a_s[012] results/lstm_mctx_c10_a_s[012]; do
  uv run python scripts/predict_test.py --run "$run"
done
uv run python scripts/ensemble_curves.py --config configs/ens_all6_c10_a.yaml --seed 0
# -> results/ens_all6_c10_a_s0/test_predictions.csv
```

LightGBM is deterministic for a seed. GPU training of the LSTM is not deterministic, so a
retrained LSTM gives different curves and scores (see the top-level `README.md`). On macOS, train LightGBM and
the LSTM in separate processes (one `train.py` call each); `predict_test.py` sets
`OMP_NUM_THREADS=1` itself.
