# 05-module_metabolic_regulation — how metabolic state changes module use (and arena occupancy)

**Paper:** Fig. 1D (time at arena locations), Fig. 3D–G, Fig. S3A,B; Methods "Metabolic-state regulation of time at arena locations" and "… of module expression".
**Language:** R (MASS, emmeans)

## What this stage does

1. **Arena occupancy (Fig. 1D).** Does metabolic state change how long mice spend at each location (home, not-at-pot, pots 1–4)? Gaussian GLM on log cumulative time:
   `logCumTime ~ Sex + Location + State + Sex:Location + State:Sex + Location:State` vs the same without `Location:State`, likelihood-ratio test per phase, then emmeans contrasts of state within location (BH).
2. **Module expression (Fig. 3D–G, S3).** Does metabolic state change how often each module is used? Negative-binomial GLM (`MASS::glm.nb`; a Poisson model was overdispersed):
   `Freq ~ sex + state * Module` vs `Freq ~ sex + state + Module`, LRT per phase; then pairwise state contrasts within each module (10 per module) with emmeans and BH correction. Modules significantly up or down vs fed are tallied per state and sorted into the same three recovery classes as motifs (persistent trace, refeeding-specific, recovered).

## Files

| File | Purpose | Paper |
|---|---|---|
| `code/7_FFR_MainEffectOfLocation_GLM_SexesCombined_v1.R` | Location × state Gaussian GLM and per-location plots. Select phase near the top. | Fig. 1D |
| `code/8_FFR_emmeans_LocationEffect_Posttest_SexesCombined_v1.R` | emmeans post-tests for the location model (run after script 7 in the same session; uses its `data1`). | Fig. 1D |
| `code/10_FFR_Module_glm_ForagingPhase_combinedSexes_v1.R` | Module NB GLMs for both phases (despite the name), LRT tables, emmeans contrasts, significant-only tables `emmeans_signOnly_state_Module_Interaction_sigModules_<Phase>…txt`. Commented-out blocks are earlier Poisson / mixed-model attempts kept for reference. | Fig. 3D, S3A,B |
| `code/11_PlotModuleData_FFR_SexesCombined_v1.R` | Mean ± SEM plot of each module's frequency across the five states, one PDF per module. | Fig. 3E,F examples |
| `code/venn_modules_metabolic_states.R` | Four-way Venn diagrams of modules up/down vs fed per state and phase, with membership tables. | Fig. 3 / S3 |

The recovery-class assignment for modules was done from the significant-contrast tables (the motif version of that logic is `04/code/micro_motif_3class_classification.R`, which can be pointed at the module tables). The count of state-restricted ("gated") modules (Fig. S3C) comes from module presence/absence across states — see the upset-plot scripts in `07`.

## Run order

`7_…` → `8_…` (same R session); `10_…` → `11_…` and `venn_modules_metabolic_states.R`.

## Data needed (not in this repo)

- **Per-mouse module counts** (`FFR_IndividualModuleExpression.RData` or `.txt`, from `02` step 5): columns `MouseID` (e.g. `1_Fed_Male_Exploration`), `Module` (module ID or nM), `Freq` (number of excursions), `mouse`, `state`, `sex`, `phase`.
- **Per-mouse location times** (`FFR_LocationFeatures.txt`, tab-delimited): `Mouse, Age, Phase, State, Sex, HOME, NAP, TTP1, TTP2, TTP3, TTP4` — total time (s) at home, not at a pot, and at pots 1–4. Script 7 reshapes this to long format and takes log time. These come from the EthoVision zone data; the script that summarised them is not in this repo.

State labels: `Fed`, `24hr fast`, `72hr fast`, `72hr fast + 12hr refeed`, `72hr fast + 1 week refeed`.

## Outputs

LRT result tables, full and significant-only emmeans tables, model summaries (`.RData`), and PDF plots, written to the working directory.
