# Paper → code map

Figure and panel labels follow the paper. Folder numbers refer to the top-level folders (`05` = `05-module_metabolic_regulation`, etc.). In `00`, `01` and `03`, `code/` is the current code, which gives the paper's results with default settings, and `original_code/` is the code as run for the paper.

Panels not listed (Fig. 1A–C, E, F; Fig. 2B; Fig. 3A diagram; Fig. 5A; Fig. 7A; Fig. 9G diagram) are schematics with no code.

| Figure / result | What it shows | Script(s) |
|---|---|---|
| Fig. 1D | Time at arena locations by state | `05/code/7_FFR_MainEffectOfLocation_GLM_SexesCombined_v1.R`, `05/code/8_FFR_emmeans_LocationEffect_Posttest_SexesCombined_v1.R` |
| Fig. 2A | TRACE-net architecture | `01/code/tracenet_architecture.py` (original: `01/original_code/pointnet_architecture.py`; description in `01/original_code/TRACEnet_architecture_description.md`) |
| Fig. 2C, Movie S1 | Example corrected tracking | `01/original_code/pointnet_inference.py` (video section at the end) |
| Fig. 2D | Missing keypoints by pipeline and training-set size | `01/benchmarking/test_missing_points.py` |
| Fig. 2E | Error against human labels | `01/benchmarking/test_ground_truth_accuracy.py` |
| Fig. 2F,G | Spectrograms and power spectral density | `01/benchmarking/test_spectral_analysis.py` |
| Fig. 2H | Jitter compression | `01/benchmarking/test_jitter_compression.py` |
| Fig. 2I, S1B,C | Identity-swap correction | `01/benchmarking/test_point_permutation.py` |
| Fig. S1A | Large-displacement correction | `01/benchmarking/test_large_displacement.py` |
| Fig. S1D,E | Deletion and gap recovery | `01/benchmarking/test_deletion_recovery.py` |
| Fig. 2D,E inputs | Weak vision models (201–5,008 training frames) | `01/benchmarking/weak_vision_models/` |
| Fig. 3A,B, S2 | Excursions, clustering, 39 modules | `02/code/1_…`, `2_…`, `3_…`, DeepFeats app (`02/code/deepFeats-master_b0cba36/`), `02/code/5_DeepFeatsAnalysis_FFR_v1.R` |
| Fig. 3C, Movie S3 | PHATE embedding of excursions | not in the repository |
| Fig. 3D, S3A,B | Module × state GLM; regulated module counts | `05/code/10_FFR_Module_glm_ForagingPhase_combinedSexes_v1.R` |
| Fig. 3E,F | Example modules | `05/code/11_PlotModuleData_FFR_SexesCombined_v1.R`; excursion paths `07/code/Plotting_ExcursionsWithMotifColors_v2.R` |
| Fig. 3G | Module recovery classes | `05/code/venn_modules_metabolic_states.R`, from the significant-contrast tables of `05/code/10_…` |
| Fig. S3C | Modules present only in some states | `07/code/FFR_UpsetPlots_Module.R` |
| Fig. S3D | Body weight | not in the repository |
| Fig. 4A | Motif features; stability against k | `03/code/fit_features_pca.py`, `03/code/stability_test.py` (3 frames; `WINDOW_FRAMES = 9` for the 9-frame curve). Original: `03/original_code/pose_clustering.py` (3 frames), `streaming_pca.py` + `cluster_stability.py` (9 frames) |
| Motif labels (Figs. 4–9) | Final motif model, labels, counts | `03/code/fit_kmeans.py`, `03/code/label_sessions.py`, `03/code/count_tables.py` |
| Fig. 4B, Movie S2 | PHATE embedding of motif features | not in the repository |
| Fig. 4C, S4 | Example motifs | `03/original_code/pose_clustering.py` (visualisation section; out of date, see `03/original_code/README.md`) |
| Fig. 4D | All motifs in all states | `07/code/FFR_UpsetPlots_Motif.R` |
| Fig. 4E–G | Motif × state GLMM; regulated motif counts; examples | `04/code/PoseClustering_ClusterXState_GLM_SexesCombined_v2.R`, `04/code/venn_*.R`, `04/code/15_PlotPoseClusterData_FFR_v1.R` |
| Fig. 4H | Motif recovery classes | `04/code/micro_motif_3class_classification.R`, `04/code/venn_*.R` |
| Fig. 5B–D | Motif × state effects within arena zones | `04/code/ClusterXZone_glm_Heatmap_byPhase_v3.R`, `04/code/MetabolicDialect_sigPoseClusters_HeatmapWithHighestExpressionPerState_v2.R` |
| Fig. 6A,B | Transition counts; non-randomness of motif and module order | `08/code/transition_count_matrices.py`, `08/code/nonrandomness_test.py` |
| Fig. S5A,B | Non-randomness per phase × state | `08/code/nonrandomness_test.py` |
| Fig. 6C, S5C | State changes in motif transition rules | `08/code/transition_rules_motifs_and_modules.py` |
| Fig. 7B | Motif composition of all modules by state | `07/code/FFR_Motif_Module_Heatmap_ModularClusters_claudeVersion_March4.R`; significance from `07/code/Motif_Module_LandscapeComparisonAcrossFastingStates_Step1_3_ClaudeMarch5.R` |
| Fig. 7C | Modules with state-dependent composition | `07/code/Motif_Module_LandscapeComparisonAcrossFastingStates_Step1_3_ClaudeMarch5.R` |
| Fig. 7D,E | Composition of single modules; example excursions | `07/code/FFR_sigModule_Motif_heatmap_ForSelectModule_ClaudeVersion_March3.R`, `07/code/Plotting_ExcursionsWithMotifColors_v2.R` |
| Fig. 8A–E | Metabolic-state classification from motif and module expression | `11/code/09b_micromotif_expression_table.py`, `09c_module_expression_table.py`, `glm_scale_powerset.R`, `make_figures.R` |
| Fig. 8F–K | Pseudotime axis per phase | `12/code/01_axis.py`, `03_figures.py` (input from `08/code/motif_counts_per_session.py`) |
| Fig. 8L | Gatekeeper motifs | `12/code/02_motifs.py`, `03_figures.py` |
| Fig. S6 | Motif and module counts against distance and food consumed | `10/code/*` |
| Fig. 9A,B | Segments | `09/code/06_build_segment_sequences.py`, `12_plot_segment_creation.py` |
| Fig. 9C | SegmentTransformer | `09/code/07_train_segment_model.py`, `11_plot_model_diagram.py` |
| Fig. 9D | Teacher-forced predictions, one session | `09/code/10_plot_grammar_and_roles.py` |
| Fig. 9E,F | Next-segment accuracy against baselines; per motif | `09/code/09_plot_model_analysis.py` |
| Fig. 9H | 3-class state classification from 50-s windows | `09/code/17_finetuned_classifier.py` (3-class baselines not in the repository; see `09/README.md`) |
| 5-class classification (Results, Methods) | Fine-tuned transformer and baselines | `09/code/21_finetuned_classifier_5class.py`, `13_baseline_classifier_5class.py`, `14_logistic_regression_5class.py` |
