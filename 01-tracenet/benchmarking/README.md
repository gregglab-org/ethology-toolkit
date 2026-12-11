# 01-tracenet/benchmarking — TRACE-net tests for the paper (Fig. 2D–I, S1)

The scripts that measured how well TRACE-net corrects tracks, and the weak vision models whose poor tracks were used as test input. **This is the original code, unchanged**: it uses the original TRACE-net (`../original_code/pointnet_architecture.py`), not `../code/`.

| File | What it does | Paper |
|---|---|---|
| `test_missing_points.py` | % keypoints missing per pipeline (raw, confidence-thresholded, heuristic-cleaned, TRACE-net) and training size | Fig. 2D |
| `test_ground_truth_accuracy.py` | Error against human labels (cm) for the same pipelines | Fig. 2E |
| `test_spectral_analysis.py` | Power spectrum of trajectories (vision vs TRACE-net), permutation test on band power, example spectrogram (`FS = 25` Hz) | Fig. 2F,G |
| `test_jitter_compression.py` | Adds Gaussian jitter (0.02–3 cm) to corrected tracks; measures how much TRACE-net removes | Fig. 2H |
| `test_large_displacement.py` | Displaces 10–70% of points by 0.5–8 cm; measures correction | Fig. S1A |
| `test_point_permutation.py` | Swaps keypoint identities, singly or in blocks of 1–24 frames; measures how many are resolved | Fig. 2I, S1B,C |
| `test_deletion_recovery.py` | Deletes points (random, half-plane, or blocks of frames); measures reconstruction error | Fig. S1D,E |
| `weak_vision_models/` | Small single-frame two-stage vision models trained on 200, 500, 1,000 and 5,000 labelled frames (achieved after whole-run splitting: 201, 508, 1,007, 5,008), used only to give TRACE-net poor input. Architecture, dataset (with the train/validation/test split by whole runs of frames), training and inference. | Fig. 2D,E inputs |

## Running

- **Paths:** each script builds paths from a `REPO_ROOT` in the lab's old layout (`analysis/01-pointnet/...`) or has hard-coded paths. Set the path block at the top first.
- **Imports:** put `../original_code/` (for `pointnet_architecture`, `mouse_data_utils`) and `weak_vision_models/` (for `vision_dataset`, `vision_architecture`) on `sys.path`. `vision_localizer_training.py` and `vision_keypoint_training.py` import `dataset` and `architecture`, the files' old names; change them to `vision_dataset` and `vision_architecture`.
- **Data:**
  - synthetic tests (jitter, displacement, permutation, deletion): corrected tracks, arena landmark labels, TRACE-net weights;
  - accuracy, missing-point and spectral tests: also raw vision tracks from each model, and human labels for accuracy.
- **Units:** pixels are converted to cm with the arena radius from the landmark labels (35 cm platform: `17.5 / radius`).

More detail on each script, including known issues, is in `../original_code/README.md`.
