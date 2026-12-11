# 08-transition_analysis — are transitions ordered, and does metabolic state change the ordering rules?

**Paper:** Fig. 6, S5; Methods "Transition non-randomness analysis" and "Transition structure comparison".
**Language:** Python (NumPy, pandas, numba)

## What this stage does

Two questions, each answered for motifs and for modules.

**1. Is the order non-random?** (`nonrandomness_test.py`; Fig. 6A,B, S5A,B)
- *Motifs:* collapse each session's frame labels into **runs** (consecutive identical labels), so a motif never follows itself. Invalid frames (-1) split the session into stretches. The null shuffles runs within each stretch, never placing two identical runs next to each other.
- *Modules:* one token per excursion (39 modules + one "non-modular" token). The same module may follow itself (choosing it again is a real decision). The null is a plain within-session shuffle.
- Statistic: joint entropy of the pooled (previous, next) counts; lower = more ordered. 10,000 shuffles; BH across the 10 phase × state groups.

**2. Do the ordering rules differ from fed, beyond how often each unit is used?** (`transition_rules_motifs_and_modules.py`; Fig. 6C, S5C)
- "Rules" are the **odds ratios** of a transition table, which do not change when you rescale rows or columns (i.e. when usage changes).
- For fed vs one other state in one phase, fit a log-linear "shared rules" model by iterative proportional fitting: every mouse keeps its own row and column totals; all mice share one set of odds ratios.
- Whole-table statistic: deviance (G) between observed and expected group tables. Per-transition statistic: Pearson residual of the compared state (tested only where expected count ≥ 5).
- Null: reassign state labels to whole mice (same group sizes), 10,000 times. BH across the 8 comparisons (whole-table) and across all tested cells.
- Fitting usage per mouse matters because odds ratios of a pooled table are not the average of individual mice's odds ratios.
- The script also runs the module comparison; the paper reports motifs only.

## Files

| File | Purpose | Paper |
|---|---|---|
| `code/nonrandomness_test.py` | Non-randomness permutation test for motifs and modules; null-distribution figures and `nonrandomness_joint_entropy.csv`. Uses numba for speed. | Fig. 6A,B, S5A,B |
| `code/transition_rules_motifs_and_modules.py` | Shared-rules comparison for motifs **and** modules (fits once per comparison, so it is fast). Writes `transition_rules_<level>_aggregate.csv`, `_cells.csv`, `_cells_summary.csv`, `_null.csv` and z-score heatmaps. | Fig. 6C, S5C |
| `code/transition_count_matrices.py` | Total transition count tables (log colour scale) for motifs and modules, overall and per phase × state. | Fig. 6A,B (heatmaps) |
| `code/motif_counts_per_session.py` | Frame counts of each motif per session joined to metadata, with a unique animal ID; the input to `12-pseudotime` (after dropping excluded animals and never-emerged sessions). | Fig. 8F–L input |

## Run order

Any order; each script is independent and reads the same inputs. Typical: `nonrandomness_test.py` → `transition_rules_motifs_and_modules.py` → `transition_count_matrices.py`.

Scripts find the repository root with `Path(__file__).resolve().parents[4]` (the lab layout was `analysis/08-transition_analysis/code/october_revisions/`), or a hard-coded path in interactive sessions. Point `MM_DIR`, `META_DIR`, `MODULE_CSV` and `OUT_DIR` at your data.

## Data needed (not in this repo)

See `DATA_FORMATS.md`.
- **Motif labels** (`MM_DIR`): one pickle per session, `<batch>/Trial N arena M.pkl`, holding a dict of per-frame int8 label arrays keyed by k; these scripts use `k = 21`. -1 = invalid frame.
- **Session metadata** (`META_DIR`): `foraging_metadata_<batch>.csv` with `Trial, Arena, Phase, ID, Sex, Latency to emerge, Fasting state`. The label folders are experiment batches (`24hr_fast`, `72hr_fast`, `refed`), not states; the true state comes from the metadata.
- **Module sequence table** (`MODULE_CSV`, `sequence_data.csv` from DeepFeats): one row per excursion with session key string, `start`, `stop`, `cluster` (1–71), `modular`. Non-modular clusters are merged into one NM token.

Animal identity is `ID_Sex_State` (numeric IDs are reused across sexes and cohorts; each mouse was tested in one state). Two animals are excluded everywhere: `11_Male_72hr fast` and `3_Male_Fed` (leaving 94 mice, 188 sessions).

## Outputs

CSV tables and editable-text PDF figures in `OUT_DIR`.
