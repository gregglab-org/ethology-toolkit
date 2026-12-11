# 09-transformer — SegmentTransformer: pre-training on motif sequences and metabolic-state classification

**Paper:** Fig. 9; Methods "SegmentTransformer: architecture, pre-training, and transfer".
**Language:** Python (PyTorch, scikit-learn)

## What this stage does

1. **Segments.** Each session's per-frame motif stream is collapsed into segments — maximal runs of the same motif. Each segment carries three attributes: motif (21), arena zone (the most common zone during the run), and duration in frames (log-bucketed into 12 bins, 1 to 1,024 frames).
2. **Pre-training.** A causal transformer (4 layers, d = 128, 4 heads, feed-forward 512, dropout 0.2, context of 64 segments) predicts the next segment's motif from the previous ones. The loss weights longer segments more. AdamW (lr 3e-4, weight decay 0.01), OneCycle schedule, 10 epochs, batch 64. Mice are split 80/10/10 into train/validation/test, so no test mouse is seen in training.
3. **Transfer to metabolic state.** The pre-trained encoder (plus an attention-pooling head) is fine-tuned to classify the metabolic state of a ~50-second window of segments: fed / 72-hr fasted / 1-week refed (3-class) and all five states, compared with frequency-only baselines.

## Files

| File | Purpose | Paper |
|---|---|---|
| `code/06_build_segment_sequences.py` | Per-frame CSVs → per-session segment arrays (`motif, location, duration, start_frame, end_frame`). Location is one of 13 zone columns, or "no zone" (14 location tokens). Run with `--data_dir <csv folder> --out_dir data/segment_sequences`. | Fig. 9A,B |
| `code/07_train_segment_model.py` | The SegmentTransformer: mouse-stratified splits, duration-weighted next-motif loss. Saves `training_outputs/segment_model/best_model.pt`, `config.json`, `splits.json`, `training_history.json`. | Fig. 9C |
| `code/09_plot_model_analysis.py` | Accuracy against persistence and Markov-1 baselines, per-motif top-1/top-3 accuracy; also training curves, confusion matrix, embedding plots. | Fig. 9E,F |
| `code/10_plot_grammar_and_roles.py` | Teacher-forced prediction strip for one held-out session (its other figures are not used in the paper). | Fig. 9D |
| `code/11_plot_model_diagram.py` | Architecture schematic. | Fig. 9C |
| `code/12_plot_segment_creation.py` | Schematic of frames → segments → training windows. | Fig. 9A,B |
| `code/17_finetuned_classifier.py` | 3-class transfer: pre-trained encoder fine-tuned with a small learning rate (1e-5), new head at 3e-4. | Fig. 9G,H |
| `code/21_finetuned_classifier_5class.py` | 5-class version of 17 (encoder lr 3e-5, label smoothing, class weights). | Results (5-class) |
| `code/13_baseline_classifier_5class.py` | Frequency-only MLP baseline (motif embedding → mean pool → MLP), 5 states. | Results (5-class baseline) |
| `code/14_logistic_regression_5class.py` | Logistic regression on window motif histogram + duration summaries, 5 states. | Methods (baseline) |

## Run order

```
06 → 07 → 09, 10, 11, 12
        → [classification windows, see below] → 13, 14, 17, 21
```

Scripts use paths relative to the working directory (`data/…`, `training_outputs/…`, `figures/…`). Run everything from one project folder laid out that way.

## Inputs the classification scripts need

The classification scripts (13, 14, 17, 21) read window files built by a script not included here:

- `data/splits/{train,val,test}.npz` — each holds `data`, an array of dicts, one per window, with `X_motif` (int, length 64), `X_location` (int, 64), `X_duration` (float, 64), `y_state` (int). Windows come from the same mouse-level split as pre-training.
- `data/segment_windows/state_map.json` — `{state name: integer}` for the 5 states.

The 3-class frequency-only baselines in Fig. 9H (logistic regression, bag-of-motifs MLP, baseline MLP) are not included. They use the same features and heads as scripts 13 and 14, with the data limited to the three states.

## Data needed (not in this repo)

- **Per-frame merged CSVs** (see `DATA_FORMATS.md`): `cluster_labels`, zone columns (`in_tunnel`, `in_tunnel_zone`, `in_pot1`…`in_pot4_zone`, `in_center_zone`, `in_intermediate_zone`, `in_wall_zone`), and session metadata (`Mouse.ID`, `Sex`, `Fasting.state`, `Phase`) or a filename containing them.

## Outputs

Model checkpoints (`best_model.pt` with `model_state`, `config`), `metrics.json` (accuracy, macro F1, per-class metrics, confusion matrix), training histories, and PDF figures.

## Notes

- Comments in some scripts say "125 ms per frame"; the tracking is 25 frames/s (40 ms per frame).
- Comments and folder names mention "hyena_behavior", the project name this code was developed under; it is the same data.
