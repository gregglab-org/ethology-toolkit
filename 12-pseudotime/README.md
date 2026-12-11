# 12-pseudotime — placing each mouse on a fasted-to-fed behavioral axis

**Paper:** Fig. 8F–L; Methods "Behavioral pseudotime analysis". The method works on any table of per-animal unit counts.
**Language:** Python (scanpy, scipy, matplotlib)

## What this stage does

Each session is described by how much time the mouse spent in each of the 21 motifs. The sessions are arranged along a single axis that runs from the most fasted-like (0) to the most fed-like (100), and the analysis asks where each metabolic state falls on it. Exploration and Foraging are analysed **separately and never pooled**.

1. **Composition.** For each motif, its frame count is divided by the session's total *labelled* frames. Unlabelled frames (`mm_-1`) are excluded, so poor tracking does not look like changed behavior. The unlabelled fraction is kept as a quality-control covariate.
2. **Centred log-ratio (CLR) transform.** Motif shares always sum to 1, so one motif going up pushes the others down. The CLR transform removes that coupling. Each motif's log share is taken relative to the session's average log share, after adding a tiny pseudocount (one frame relative to the median session). All tests use these values.
3. **Behavioral map, per phase.** The steps are scale, principal components (10), a 15-nearest-neighbour graph of sessions, and a 10-component diffusion map (scanpy, seed 0).
4. **Axis direction and starting point.**
   - The diffusion component that best separates fed from 72-hr fasted mice is chosen and oriented so that fed scores high.
   - The **root** (starting point) is the 72-hr fasted session furthest toward the fasted end.
   - Diffusion pseudotime (`scanpy.tl.dpt`) then measures each session's distance from the root along the graph. Distances are converted to percentiles: 0 = most fasted-like, 100 = most fed-like.
5. **Tests, with the animal as the unit.** Permutation tests shuffle state labels across animals 10,000 times. They test:
   - whether the states differ at all;
   - whether fed > 24 hr > 72 hr;
   - whether the fasted state is an "out-and-back" excursion (both fed and refed sit above 72 hr);
   - whether 24 hr lies between fed and 72 hr;
   - where each refed group sits relative to fed.

   Every test is repeated leaving out one animal at a time.
6. **Robustness.**
   - The axis is rebuilt from every other 72-hr root.
   - It is rebuilt from the fed end instead.
   - It is rebuilt using only well-tracked sessions (≤ 25% unlabelled frames).
   - It is checked against latency to emerge from the home cage, which was not used to build it, both raw and after removing the effect of the unlabelled fraction.
   - Trial, arena and sex are checked as possible confounds.
7. **Motif-level contrasts.**
   - Every pair of states (10 pairs × 21 motifs × 2 phases) is compared with a Mann–Whitney test, with Benjamini–Hochberg correction within each contrast. Effect size is Hedges' g.
   - **Gatekeeper motif:** significant, and *every* animal of one group lies on the other side of every animal of the other group (no overlap), so one session classifies the animal. A **near-miss** is significant with ≤ 3 animals in the overlap.
   - The analysis also classifies when each motif changes during fasting (early / late / transient / unchanged, from the 24-hr and 72-hr contrasts), how completely each motif returns after refeeding, and how well the two phases agree.

## Files

| File | Purpose | Paper |
|---|---|---|
| `code/common.py` | Shared settings and helpers: input/output paths, motif and state lists, colours, `load()` (composition, CLR, QC columns), Benjamini–Hochberg, Hedges' g, `separation()` (gap or overlap between two groups and the overlap count), figure style. Importing it **creates** `tables/`, `figures/`, `figures/panels/`, `reports/` under the output folder. | — |
| `code/01_axis.py` | Builds the axis per phase. Also runs all permutation tests with z-scores and leave-one-animal-out, the fed-rooted comparison, root stability, latency validation, confound checks and the well-tracked rebuild. Writes `session_pseudotime.csv`, `state_summary.csv`, `permutation_tests.csv`, `root_stability.csv`, `axis_*.csv`, `confound_controls.csv`, `diffusion_component_selection.csv`, `welltracked_axis_<phase>.csv`. | Fig. 8F–K |
| `code/02_motifs.py` | Runs all 420 motif × contrast tests, the gatekeeper / near-miss flags, onset classes, refeeding return, the projection of fed animals onto the fasted–refed line, cross-phase agreement, and the paired phase difference. Writes `all_contrasts_motifs.csv`, `gatekeeper_matrix.csv`, `motif_onset.csv`, `refeeding_return.csv`, and related tables. | Fig. 8L |
| `code/03_figures.py` | Draws all figures from the tables (PNG and editable-text PDF, plus each panel on its own), then checks that no PDF contains raster images. See the figure list below. | Fig. 8F–L |
| `code/run_all.py` | Runs the stages in order with fixed seeds (`PYTHONHASHSEED=0`) and a writable numba cache. | — |
| `code/requirements.txt`, `code/environment.yml` | Exact package versions used: Python 3.11, scanpy 1.11.5, anndata 0.12.19, numpy 2.4.6, pandas 2.3.3, scipy 1.17.1, scikit-learn 1.9.0, numba 0.67.0, matplotlib 3.11.1 (plus `fpdf2`, `pypdfium2` and `python-docx` for the report scripts not included here). | — |

**Figures made by `03_figures.py`:**

| Figure | Shows |
|---|---|
| `fig1` | Each phase's axis by state, with the root marked, and the axis plotted against latency to emerge. |
| `fig2` | Motif onset during fasting, and the agreement between phases. |
| `fig3` | Gatekeeper dot plots per animal. |
| `fig4` | Why the phases are analysed separately. |
| `fig5` | Where fed falls between 72-hr fasted and 1-week refed. |
| `fig6` | Heatmap of all motifs × animals. |
| `fig7` | The 10-contrast gatekeeper matrix. |
| `fig8` | Fasting and refeeding shown on one axis. |
| `fig9` | The four sequential steps. |
| `fig10` | Percentile rescaling as a check (it does not reorder sessions). |

**`run_all.py`** also lists `04_reports.py`, `05_methods.py` and `06_methods_pseudotime.py` (prose-report generators, not included), so it stops with an error after stage 03, once all tables and figures are written. Run `01`–`03` directly to avoid this.

## Run order

`01_axis.py` → `02_motifs.py` → `03_figures.py` (each reads only what the earlier stages wrote). Runtime is a few minutes; the leave-one-animal-out permutation tests dominate it. For a quick pilot, lower `N_PERM` at the top of `01_axis.py`.

Paths:
- By default the input is `motif_counts_per_session_94mice.csv`, two folders above `code/`, and output goes to the folder containing `code/`.
- Set the environment variables `FFR_DATA` (input CSV) and `FFR_OUT` (empty output folder) instead, so results are not written into this repository.
- Set `NUMBA_CACHE_DIR` to a writable folder before importing scanpy if running scripts by hand (e.g. chunk by chunk in RStudio).

## Data needed (not in this repo)

One CSV, one row per session (188 = 94 animals × 2 phases):

| Column | Meaning |
|---|---|
| `animal_id` | Unique animal key, `ID_Sex_State` (e.g. `41_Male_24hr fast`). Use this, never `mouse_id`. |
| `mouse_id`, `sex`, `age` | From metadata (`age` is constant). |
| `metabolic_state` | `Fed`, `24hr fast`, `72hr fast`, `72hr fast + 12hr refeed`, `72hr fast + 1 week refeed` |
| `phase` | `Exploration` / `Foraging` |
| `latency_to_emerge` | Seconds; only recorded for fed, 24 hr and 72 hr. |
| `batch`, `trial`, `arena` | Session location in the raw data (used as confound checks). |
| `emerged`, `n_frames` | QC: mouse left the home cage; frames in the label array (~45,260). |
| `mm_-1` | Unlabelled frames. |
| `mm_0` … `mm_20` | Frame counts per motif. |

This table is made by `08-transition_analysis/code/motif_counts_per_session.py`. The "94mice" version drops the two excluded animals (`3_Male_Fed`, `11_Male_72hr fast`) and the sessions where the mouse never emerged. That filtering was done outside the script.

## Outputs

About 20 CSV tables in `tables/` and the figures above in `figures/` and `figures/panels/`.
