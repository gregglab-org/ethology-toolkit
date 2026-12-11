# 10-outcome-regression — do motif and module counts track foraging outcomes?

**Paper:** Fig. S6; Methods "Distance Travelled and Food Consumed Regression".
**Language:** R (glmmTMB, MASS)

## What this stage does

For each mouse and phase, relates how often it used each motif and module to two outcomes: **total distance travelled** (energy spent) and **food consumed** (reward). Negative-binomial models are used because counts are overdispersed.

1. **Omnibus test (one model across all units):** does the outcome predict unit counts overall?
   `Count ~ Sex + Outcome + (1 | Mouse) + (1 | Unit)` vs `Count ~ Sex + (1 | Mouse) + (1 | Unit)`, LRT, per phase and unit type (motifs, modules). BH within each outcome across the four tests.
2. **Per-unit tests:** for each motif and each module separately,
   `count ~ Sex + Outcome` vs `count ~ Sex` (NB GLM, `MASS::glm.nb`), LRT; BH across units. Gives the number and direction of units linked to each outcome.

Food consumed was not recorded for 24-hr fasted mice, so those models use 73 mice; distance models use all 94.

## Files

| File | Purpose |
|---|---|
| `code/NB_GLMM_Omnibus_Distance_MicroMotifs.R` | Omnibus NB GLMM, distance → motif counts, per phase. |
| `code/NB_GLMM_Omnibus_Distance_Modules.R` | Omnibus NB GLMM, distance → module counts (nM excluded). |
| `code/NB_GLMM_Omnibus_FoodConsumed_MicroMotifs.R` | Omnibus NB GLMM, food consumed → motif counts. |
| `code/NB_GLMM_Omnibus_FoodConsumed_Modules.R` | Omnibus NB GLMM, food consumed → module counts. |
| `code/BH_Correct_GLMM_Omnibus.R` | Adds BH-adjusted p-values to the four omnibus result files per outcome; writes `NB_GLMM_Omnibus_BH_Summary.csv`. |
| `code/NB_GLM_ModuleMM_Distance_FullVsReduced.R` | Per-unit NB GLMs with distance. |
| `code/NB_GLM_ModuleMM_FoodConsumed_FullVsReduced.R` | Per-unit NB GLMs with food consumed. |
| `code/Plot_NB_GLM_HeatmapAndDotplot.R` | Significance heatmap and effect-size dot plot across units × (phase, outcome). |
| `code/Plot_NB_GLM_VolcanoAndSummary.R` | Volcano plots and bar plot of significant-unit counts. |

## Run order

Four omnibus scripts → `BH_Correct_GLMM_Omnibus.R`; two per-unit scripts → two plotting scripts.

## Data needed (not in this repo)

One tab-delimited table, one row per mouse × phase (`AllFFR_Combined_Distance_SandSeed.txt`):

| Column(s) | Meaning |
|---|---|
| `MouseID`, `Sex`, `State`, `Phase` | Identity (scripts build `MouseID_Sex_State` as the unique animal key). |
| `Distance` | Total path length in the session (cm). |
| `FoodConsumed` | Seed eaten (g); NA for 24-hr fasted mice. |
| `Pot1`–`Pot4`, `TotalSand` | Sand displaced from each pot (g); not used in the final models. |
| `mm_0` … `mm_20` | Frame counts of each motif. |
| `Module_nM`, `Module_4` … `Module_71` | Number of excursions of each module (39 modules + nM). |

Numbers may be stored with thousands separators (e.g. `"4,325.5"`); the scripts strip them.

## Outputs

Per-phase LRT tables (`…_FullVsReduced_<Phase>.csv`, `NB_GLMM_Omnibus_*_BH.csv`) and PDF figures.
