# 02-deepfeats_modules — excursion segmentation and foraging modules (DeepFeats)

**Paper:** Fig. 3A,B, Fig. S2; Methods "Foraging Excursion Module Detection".
**Language:** R (DeepFeats is an R/Shiny app)

## What this stage does

Splits each 30-minute session into **round-trip excursions** (leave the home-cage tunnel → return), describes each excursion with a 52-number feature vector ("phenovector": shape, speed, distance, visits and time at each pot, tunnel, wall/centre zones, etc.), and clusters the excursions. Clusters that pass a reproducibility test are the **foraging modules**.

In this study: several thousand excursions from 94 mice → 71 clusters → **39 modules** (the rest are "non-modular", nM).

Clustering: scale the 52 measures → PCA to 22 components (~95% variance) → hierarchical clustering (`hclust`, Ward.D2) → `cutreeDynamic` (deepSplit = 4, minimum cluster size 10). A null in which the feature matrix is randomly resampled (10,000 iterations) checks that the data hold more real structure than chance. Each cluster's reproducibility is then tested by permutation ("ratio test" / in-group proportion via `clusterRepro`-style code in `modules.R`), and clusters with q < 0.1 are kept as modules.

**Important:** modules are built from the lab's **Noldus EthoVision centre-point tracking**, not from the TRACE-net keypoints. The two tracking streams are aligned by frame later (see `DATA_FORMATS.md`).

## Files

| File | Purpose |
|---|---|
| `code/1_PrepareExcursionFiles_NoldusToDFconvert_multipleSheets_FFR_CH.R` | Reads EthoVision "raw data" Excel exports (one sheet per trial), pulls metadata (sex, phase, state, mouse ID, latency to emerge) from the sheet header, renames columns to the DeepFeats standard (`RecordTime, X, Y, Area, …, inTunnel, Pot1–4, Sector1–4, Center, Intermediate, Wall, …`) and writes one tab-delimited text file per trial. |
| `code/2_CenterTheXYCoordinates_FFR.R` | Shifts each file's X/Y so all sessions share a coordinate frame (adds `Xc`, `Yc`). |
| `code/3_FixStartOfExcursionInRawDataFile_CH.R` | Fixes files where the mouse is already on the platform at the first frame, so the first excursion is detected correctly. |
| *(step 4)* | Run the DeepFeats app on the prepared files (see `deepFeats-master_b0cba36/demo.R`). This finds excursions, computes phenovectors, clusters, and runs the reproducibility permutations. Save the session; it produces the `.Rdata` outputs listed below. |
| `code/5_DeepFeatsAnalysis_FFR_v1.R` | After the app: re-creates the training dendrogram with the same settings as the app, computes centroids, keeps centroids of significant clusters (modules), and tallies module counts per mouse (plus summed nM counts) into a per-mouse table for the GLMs in `05`. The final section (grouping modules into 12 families) is not used in the paper. |
| `code/deepFeats-master_b0cba36/` | The lab's own DeepFeats package (commit b0cba36), from earlier papers (Hörndli et al. 2019 *Cell Rep*; Bonthuis et al. 2022 *Cell Rep*). Entry point `deepFeats.R` (`deepFeats()` launches the Shiny app); `input_stage.R` (file reading), `exc_finder.R` (excursion detection), `phenovectors.R` / `phenovector_supplement.R` / `pv_functions.R` / `pv_tuning.R` (feature computation), `modules.R` (clustering, `cutreeDynamic`, permutation/IGP reproducibility, parallelised), `analysis.R` (downstream plots/tests), `igp_cpp.cpp` (fast in-group-proportion via Rcpp), `demo.R` (how to start a session from files without the upload UI). |

## Run order

`1_…` → `2_…` → `3_…` → DeepFeats app (`demo.R`) → `5_DeepFeatsAnalysis_FFR_v1.R` → then `05-module_metabolic_regulation`.

All scripts use `setwd()` / `load()` with the original author's Dropbox paths; change these.

## Data needed (not in this repo)

- **EthoVision exports:** Excel workbooks, one sheet per trial, with a metadata block at the top (rows like `Sex`, `Phase`, `state`, `ID`, `Appearance`/`Latency to emerge`) followed by a per-frame table: time, X, Y, area, elongation, velocity, and 0/1 zone columns (in tunnel, tunnel entry/zone, arena, Pot1–4, Sector1–4, Center, Intermediate, Wall, Moving/NotMoving, Distance).
- Arena zones are defined in EthoVision (pots, tunnel zone, wall/intermediate/centre rings, sectors).

## Outputs

DeepFeats app outputs (R `.Rdata`, prefix `FFR_correctedFilesAndOddMouseRemoved_121125_`):

| Object | Contents |
|---|---|
| `phenovectors` | One row per excursion, 52 scaled features. |
| `cluster_data` / `cluster_data_ratioTest` | One row per excursion: cluster ID, `partition` (train/test), significance of its cluster. |
| `meta_data` | Per excursion: mouse, sex, phase, state, excursion number, start/stop frames. |
| `centroids`, `ratioData`, `temporal_data` | Cluster centroids, reproducibility test results, per-excursion time series. |

Downstream tables made from these:
- **Per-mouse module counts** (`FFR_IndividualModuleExpression.RData` / `.txt`): columns `MouseID` (e.g. `1_Fed_Male_Exploration`), `Module`, `Freq`, `mouse`, `state`, `sex`, `phase`. Used by `05`.
- **Per-excursion export** (`sequence_data.csv`): one row per excursion with a key string (`Mouse=1;Age=Adult;Phase=Exploration;State=Fed;Sex=Male;…;coords=<start>-><stop>;order=<n>;`), `start`, `stop` (frame numbers, 1-indexed, inclusive), `cluster` (1–71), `modular` (TRUE for the 39 modules), `partition`. Used by `08` and `11`.
- **Per-frame merged table** (one CSV per session with motif and module labels per frame): see `DATA_FORMATS.md`. Used by `06`, `07`, `09`. The script that merged module labels onto frames is not in this repo.

The 39 module IDs: 4, 5, 8, 10, 13, 15, 17, 18, 19, 20, 25, 26, 27, 28, 29, 31, 33, 36, 37, 40, 42, 43, 44, 47, 48, 49, 50, 52, 53, 56, 57, 59, 61, 62, 63, 66, 69, 70, 71.
