# 07-syntax_and_dialect — motif composition inside modules ("dialects") and which units occur in which states

**Paper:** Fig. 7B–E; Methods "Within-module motif composition shifts". Upset plots: Fig. 4D and S3C.
**Language:** R (glmmTMB, emmeans, vegan, UpSetR)

## What this stage does

Asks whether mice carry out the **same module** with **different motifs** depending on metabolic state. Each frame inside an excursion has both a module label and a motif label, so for each mouse we can count frames of each motif within each module.

Run once per phase:
1. **Whole landscape:** PERMANOVA (`vegan::adonis2`, Bray–Curtis on per-mouse module×motif proportions, `~ Fasting.state + Sex`, 999 permutations) plus `betadisper` to check group spread.
2. **Which modules:** per module, NB GLMM `n_frames ~ Fasting.state + cluster_labels + Sex + (1 | mouse)` vs without `Fasting.state`, offset `log(total_frames)`; LRT; BH across modules.
3. **Which motifs within those modules:** (3a) per motif, `n_frames ~ Fasting.state + Sex + (1 | mouse)` vs `~ Sex + (1 | mouse)`, same offset; (3b) emmeans post-hoc between states for significant motifs.

## Files

| File | Purpose | Paper |
|---|---|---|
| `code/Motif_Module_LandscapeComparisonAcrossFastingStates_Step1_3_ClaudeMarch5.R` | **Main analysis:** steps 1, 2, 3a, 3b above. Set `PHASE` at the top. | Fig. 7B (asterisks), 7C |
| `code/FFR_sigModule_Motif_heatmap_ForSelectModule_ClaudeVersion_March3.R` | Heatmaps of motif proportions within selected significant modules, by state (per-mouse proportions averaged across mice), saved per module. | Fig. 7D,E (top) |
| `code/FFR_Motif_Module_Heatmap_ModularClusters_claudeVersion_March4.R` | Heatmap of motif composition across all modular clusters for one phase × state (set `PHASE`, `FASTING_STATE`). | Fig. 7B |
| `code/Plotting_ExcursionsWithMotifColors_v2.R` | Plots an excursion's path (x, y over time) coloured by motif, for illustrating modules. | Fig. 7D,E (bottom) |
| `code/FFR_UpsetPlots_Motif.R` | Upset plot: which motifs occur in which states. | Fig. 4D |
| `code/FFR_UpsetPlots_Module.R` | Upset plot: which modules occur in which states (state-restricted modules). | Fig. S3C |

## Run order

Upset plots (any time) → `Motif_Module_Landscape…March5.R` (Exploration, then Foraging) → heatmap and trajectory plotting scripts for the significant modules.

## Data needed (not in this repo)

- **Per-frame merged CSVs**, one per session (see `DATA_FORMATS.md`), with `cluster_labels` (motif 0–20, -1 = none), `module_labels` (DeepFeats cluster during excursions, NA otherwise), zone columns, `X`/`Y` position (for trajectory plots), `Trial`, `Arena`, `Phase`, `Mouse.ID`, `Sex`, `Fasting.state`. The scripts read every `.csv` in `input_dir`. File names look like `trial10_arena3_mouse17_Exploration_72hr fast + 12hr refeed.csv`.
- **DeepFeats cluster significance** (`…_cluster_data_ratioTest.Rdata` from `02`): used to keep only the 39 modular clusters.

Scripts build a unique mouse ID from mouse number × sex × state, drop motif -1 frames, and drop frames outside excursions.

## Outputs

PERMANOVA / betadisper results, per-module and per-motif LRT tables (with BH-adjusted p), emmeans tables, heatmap PDFs and upset plots.
