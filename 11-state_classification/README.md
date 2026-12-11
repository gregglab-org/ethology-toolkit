# 11-state_classification — per-session expression tables and metabolic-state classifiers

**Paper:** Fig. 8A–E; Methods "Classification of metabolic state from motif and module expression frequency".
**Language:** Python (pandas) and R (glmnet, nnet, ggplot2)

## What this stage does

1. **Expression tables.** Per session, the frames spent in (and number of entries into) each motif and each DeepFeats cluster, overall and per arena zone.
2. **Classifiers.** Ridge multinomial logistic regression (`cv.glmnet`, alpha = 0) predicts metabolic state from motif features, module features, or both. Features are standardized; sex and phase are unpenalized covariates; 5-fold cross-validation with folds grouped by mouse; λ by the one-standard-error rule. Reported: accuracy, macro and weighted F1, held-out confusion matrices, cross-validated McFadden R² against a sex + phase model, and its split into unique and common parts per feature set. Targets: the five states, and three pooled states (fed; fasted = 24 + 72 hr; refed = 12 hr + 1 week).

## Files

| File | Purpose |
|---|---|
| `code/config.py` | Paths (`REPO_ROOT`, motif label, metadata and zone folders), `FPS = 25`, `STATE_CANON` (state name → order). Also holds settings for a hidden-state model that is not part of this repository; only the paths and state names are used here. |
| `code/09b_micromotif_expression_table.py` | Motif expression tables from the k = 21 labels: `mm_expression_long.csv`, `mm_zone_expression_long.csv`, `mm_session_metadata.csv`. |
| `code/09c_module_expression_table.py` | Module expression tables from the DeepFeats per-excursion export: frame occupancy and number of excursions per cluster, also per zone. |
| `code/glm_scale_powerset.R` | The classifiers, for every combination of feature sets on a common set of sessions; 5-state and 3-state targets; confusion matrices, accuracy, F1, McFadden R² and its partition. Its scale list also names a hidden-state table (`HS`); when that file is absent the script skips it and uses motifs and modules only. |
| `code/make_figures.R` | Confusion-matrix figures from the `glm_scale_powerset.R` outputs. |

## Run order

`09b` and `09c` → `glm_scale_powerset.R` → `make_figures.R`. Set the paths in `config.py` and `EXPORT_DIR` at the top of the R scripts first.

## Data needed (not in this repo)

See `DATA_FORMATS.md`.
- Motif label pickles (`MM_LABELS_ROOT`), k = 21, −1 = invalid.
- Session metadata CSVs (`foraging_metadata_<batch>.csv`).
- Per-frame zone occupancy CSVs, one per session (`Trial t arena a.csv`), 18 overlapping 0/1 columns.
- DeepFeats per-excursion export `sequence_data.csv`.

Frame alignment: motif label i is the centre of a 3-frame window, so it lines up with zone row i + 1; module `start`/`stop` are 1-indexed (from R) and map to zone rows `start-1 … stop-1`.

## Outputs

Long tables (`session_id, folder, trial, arena, metabolic_state, metabolic_order, phase, sex, mouse_id, mouse_uid, <unit>, [zone], frame_count, onset_count, total_valid_frames, [zone_valid_frames], occupancy_frac`), classifier result CSVs (`powerset_*`), confusion matrices and PDFs.
