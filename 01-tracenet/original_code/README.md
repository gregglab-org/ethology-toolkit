> **About this folder.** The lab's original TRACE-net code ("PointNet"), exactly as run for the paper, with its original README below (unchanged). The current code is in `../code/` (see `../README.md`, "Differences from the original code").
> Paths in the README below refer to the original layout: `pointnet_*.py`, `mouse_data_utils.py` and `docs/TRACEnet_architecture_description.md` are in this folder; `test_*.py` are in `../benchmarking/` (`metrics.py` is not included); `00-vision/code/other_vision_models/` is `../benchmarking/weak_vision_models/`.

# 01-tracenet — TRACE-net keypoint trajectory correction (training, inference, tests)

**Paper:** Results "Development of TRACE-net…", Fig. 2, Fig. S1, Movie S1; Methods "Heuristic keypoint cleaning" and "TRACEnet".
**Language:** Python (PyTorch). Training and inference assume a CUDA GPU.
**Input:** raw tracks from `00-vision`. **Output:** corrected tracks used by `03-micro_motifs`.
**Full mathematical description:** `docs/TRACEnet_architecture_description.md`.

> **Naming.** In code the model is `PointCorrectionNet` and files are `pointnet_*`; "PointNet" in comments means TRACE-net. Only the current architecture is included.

---

## How it works

TRACE-net (TRAjectory Correcting Equivariant network) corrects keypoint tracks using the other body points and the surrounding frames. It works on **coordinates, not images**.

- **Equivariant by construction.** Every coordinate update is a weighted sum of differences between points, with weights computed only from distances scaled by body size. So if the input is shifted, rotated or scaled, the output shifts, rotates or scales the same way. The network doesn't care where the animal is, which way it faces, or how big it looks in pixels. **Video resolution does not matter to the architecture.**
- **Layers** (`pointnet_architecture.py`):
  1. 3-frame "vector convolution" (`PointConv`) with median-based scaling;
  2. "message passing" across all frames of the clip (`MessagePassingFrames`), with a learned time-lag code;
  3. convolution; 4. message passing; 5. convolution.

  Each convolution trims one frame from each end, so a T-frame clip returns T − 6 corrected frames. Every layer outputs coordinates; all five are supervised.
- **Missing points** are filled before the network with the body centre plus random noise scaled to body size. A 0/1 mask tells the network which points are placeholders.
- **No extra human labels.** Training targets come from the vision model's own output after aggressive **heuristic cleaning**, which removes doubtful points. The network then learns to undo synthetic corruptions applied to those targets. Cleaned-away points are excluded from the position loss but still covered by the smoothness losses.

### Heuristic cleaning (`read_trial_data(folder, clean=True)`)

Fitted separately for each video:

1. Points below the confidence cut-off are removed (default 0.35; inference and tests pass 0.5).
2. Reference statistics come from high-confidence points (> 0.5) in that video:
   - for each point pair, the 2.5th–97.5th percentile distance range;
   - for each triangle of the first 12 points, its usual left/right orientation;
   - for each point, the 97.5th percentile frame-to-frame movement.
3. Each frame, points collect penalty "votes" for:
   - distances more than 25% beyond the usual range;
   - triangles flipped from their usual orientation;
   - jumps more than 1.5× the usual maximum.

   The highest-scoring point is removed if its score is at least 0.05, then votes are recomputed. This repeats until nothing is removed (at most 25 rounds).
4. Tail rules: the two distal tail points (12, 13) can be penalised but cannot penalise others, and are excluded from triangles.
5. Videos where the nose is confidently tracked in fewer than 10,000 frames are skipped ("the mouse likely didn't emerge"): the function returns `None`.

The same function appears in three files (see "Files"); the copies are identical except for file loading.

---

## Files

| File | What it does | Notes |
|---|---|---|
| `pointnet_architecture.py` | `FourierEmbedding`, `MessagePassingFrames`, `PointConv`, `PointCorrectionNet`, and `layer_loss` (Huber position loss + skeletal-distance smoothness + acceleration penalty). | Importable module. `npoints` is a parameter (default 14) but **`layer_loss` hard-codes point indices** (ears 2,3; hips 8,10; tail 11,12,13), a 14-long acceleration weight vector, and a Huber threshold of 25 px in absolute pixel units (the comment "about 10 pixels" is wrong). |
| `mouse_data_utils.py` | Shared helpers for 00, 01, 03: pickle `load`/`save`, skeleton plotting, NaN-gap tools, label/landmark readers, arena circle, tunnel centre, crop extraction, heatmap decoding, augmentation helpers, and `read_trial_data` (loading + heuristic cleaning). | Importable module; the canonical copy of the cleaning. |
| `pointnet_training.py` | Training script: loads and cleans every session's raw vision tracks into memory, defines the augmentations, builds batches (`make_batch`), trains. | Has its own copy of `read_trial_data` (lines 66–254). Functions ending `_old` are earlier versions kept in the file; the un-suffixed ones are used. **No `import os`**: it ran in a session where `os` was already loaded; add the import. |
| `pointnet_inference.py` | Inference: own copy of `read_trial_data` (lines 32–231), `prep_input` (one window → network input), then a loop that corrects every video in a folder of raw tracks and saves `<video> coordinates.pkl`. The final section (from "Making videos", line 493) renders comparison videos. | As written, the main loop runs a **weak-model benchmark** (`data_size = 5008`, line 310). For the primary model, point `model_path` and the folders at the primary weights and tracks. **Missing imports**: `os`, `cv2`, and `MouseData` (line 322, from `00-vision/code/other_vision_models/vision_dataset.py`; only used for an optional filter that is commented out, so the line can be deleted). |
| `metrics.py` | Original all-in-one benchmarking across weak-model sizes (accuracy vs labels, missing points, spectra). | The `test_*` scripts below reorganise the same analyses more cleanly; kept as the record. |
| `test_missing_points.py` | % keypoints missing per pipeline (raw, confidence-thresholded, heuristic-cleaned, TRACE-net) and training size. | Fig. 2D |
| `test_ground_truth_accuracy.py` | Error vs human labels (cm) for the same pipelines. | Fig. 2E. Imports `vision_dataset` from `POINTNET_CODE_ROOT`; that file is in `00-vision/code/other_vision_models/`, so add that folder to `sys.path`. |
| `test_spectral_analysis.py` | Power spectral density of trajectories (vision vs TRACE-net), permutation test on band power, example spectrogram. `FS = 25` Hz. | Fig. 2F,G |
| `test_jitter_compression.py` | Add Gaussian jitter (0.02–3 cm) to corrected tracks; measure how much TRACE-net removes. | Fig. 2H |
| `test_large_displacement.py` | Displace a fraction (10–70%) of points by 0.5–8 cm; measure correction. | Fig. S1A |
| `test_point_permutation.py` | Swap keypoint identities, singly or in blocks lasting 1–24 frames; measure how many are resolved. | Fig. 2I, S1B,C |
| `test_deletion_recovery.py` | Delete points (random, half-plane, or whole frame blocks at the start, middle or end of a clip); measure reconstruction error. | Fig. S1D,E |

All test scripts convert pixels to cm with the arena radius from the landmark labels (35 cm diameter platform → `17.5 / radius`). Most derive paths from a `REPO_ROOT` assuming the lab's old layout (`analysis/01-pointnet/...`); some use placeholders like `'<BEST_VISION_RESULTS>'`. **Set the path block at the top of each test before running.**

---

## Settings used for the paper

| What | Value | Where |
|---|---|---|
| Model size | `frame_emb_dim = mlp_middle_dim = mix_dim = 768`, `max_frames = 32` (Fourier code with 16 wavelengths) | training line 1021; inference line 296; tests `MODEL_DIM`, `MAX_FRAMES` |
| Training clips | 24 frames (75%) or 32 frames (25%), batch 16 | training lines 1063–1068 |
| Confidence thresholds (training) | input 0.35, target 0.65 | training line 1067 |
| Augmentations per clip | identity swaps 75% (weighted toward left/right pairs and nose↔tail base; up to 4 swaps per frame, often repeated across frames); reflection about the spine 50% (10% of frames, short runs); half-plane deletion 25%; deletion of a block of frames 1/3 (Poisson length, mean 3); isolated deletions 50% (each point 5%); large correlated noise 50% (5–50% of body spread); jitter 50% (0–10%) | `make_batch` (line 822) |
| Loss | per-layer: Huber position (τ = 25 px) weighted by part (nose 2, body 1, tail centre 0.65, tail tip 0.25) + 1/25 × skeletal smoothness (hip–tail-base, tail segments, ears ×5) + 1/50 × acceleration (nose ×0.25); mean over 5 layers plus the last layer again | `layer_loss`; training lines 1043–1046 |
| Optimiser | Adam; warm-up to 2e-4 over 3,000 steps; ×0.95 every 25,000 steps; 200,000 steps; gradient clipping 1, then 0.25 after 1,000 steps | training lines 1053–1160 |
| Data refresh | every 2,500 steps one in-memory session is swapped for a random other session | training ~line 1180 |
| Inference window | 24 frames, stride 1, so each frame is averaged over up to 18 windows, weighted by the fraction of points present in each window's input | inference lines 397–460 |
| Missing-frame rule | frames whose total weight < 1.5 (about 3 points present on average) are set to NaN | inference line 471 |
| Cleaning at inference | `read_trial_data(..., clean=True, conf_thresh=0.5)` | inference line 382 |
| Placeholder noise | median per-frame spread of the first 12 points over 100 random windows | inference lines 400–423 |

---

## Data formats

- **Input (raw vision):** a folder per video containing `xy_coordinates.pkl` (float16 `(n_frames, 14, 2)`, pixels) and `confidence.pkl` (float16 `(n_frames, 14)`). See `00-vision`.
- **Output:** `<video name> coordinates.pkl`, float16 `(n_frames, 14, 2)` in original pixel coordinates; frames judged to have no animal are NaN. The lab stored these as `best_pointnet_tracking_results/<batch>/Trial     N arenaM coordinates.pkl`.
- **Weights:** `.pt` dict with `model_state_dict` (and `optimizer_state_dict` from training).
  - `pointnet_new_architecture_all_data.pt` — main model, trained on the primary vision output of all sessions.
  - `pointnet768_<size>_examples*.pt` — one per weak vision model, each trained on that model's outputs.

---

## Reproducing

**Correct tracks with existing weights:**
1. In `pointnet_inference.py`: add the missing imports; delete the `MouseData` lines (322–330); set `model_path`, the raw-tracks folder and the output folder.
2. Run the main loop on one video first and check the printed ms per frame.
3. If a reference output exists for the same video, compare arrays: they agree closely but not bit-for-bit, because placeholder noise is random.

**Retrain the main model:**
1. In `pointnet_training.py`: add `import os`; set `raw_tracking_folder` (line 42, primary vision outputs) and `save_path` (line 1036).
2. Do a short trial run (e.g. 1,000 iterations) to time it. The full schedule is 200,000 iterations.
3. Memory: all sessions' cleaned tracks are held in RAM (~200 sessions × 45k frames × 14 points × 2, as float32 ≈ 1 GB).

**Benchmark tests:** set the path block in each `test_*.py`. The synthetic tests (jitter, displacement, permutation, deletion) need only corrected tracks, landmark labels and the main weights. The accuracy, missing-points and spectral tests also need raw vision outputs and, for accuracy, human labels.

---

## Adapting to new data

### Same skeleton (14 points), different videos

- **Resolution and image scale:** no change to the network. Two things are in absolute pixels:
  - the 25-px Huber threshold in `layer_loss`, which matters only for training (scale it with body size if retraining);
  - nothing in inference: cleaning thresholds are learned per video from that video's own statistics.
- **Frame rate:** the network learned motion and smoothness at ~25 frames/s, and a 24-frame window is ~1 s. At very different rates, resample tracks to ~25 frames/s before correction, or retrain on data at the new rate.
- **Retraining for a new setup** needs only the new vision outputs (no labels). This is the recommended route if the cleaning removes much more than usual or corrected tracks look wrong in overlays.

### Different animal or keypoint set

Change all of the following, then retrain (inference alone cannot be reused):

| Item | Where |
|---|---|
| Number of points | `PointCorrectionNet(npoints=…)` in training, inference, tests |
| Loss: which pairs are held at stable distances, part weights, acceleration weights | `layer_loss` (indices 2, 3, 8, 10, 11, 12, 13); training lines 1043–1046 |
| Cleaning: which points form the "core" for triangle orientation (`npoints_core = 12`), and which cannot vote (`if p2 <= 11`) | all three copies of `read_trial_data` |
| Body-spread scale and placeholder centre computed from the first 12 points (`[:12]`) | `make_batch`, `prep_input`, inference loop |
| Swap-probability matrix by point name (`part_names`, `C[...]`) | training lines 265–286 |
| Reflection augmentation: spine indices `[0,1,4,6,9,11]` and left/right swap (`flip_handedness`) | training lines 525–620 |
| "Mouse didn't emerge" rule (nose confident in < 10,000 frames) | `read_trial_data` |
| Minimum points per window (`num_present < model_frames * 3`, `/ 14`) | `prep_input` |

The ideas transfer to any skeleton:
- equivariant coordinate updates from point-to-point differences;
- self-supervised training on cleaned tracker output;
- deletion, swap and reflection augmentations;
- deep supervision.

Point pairs that should keep a stable distance and left/right pairs must be chosen anew for the new animal.

---

## Checks after any run or adaptation

- Fraction of frames with a corrected pose (excluding times the animal is out of view) and fraction of points removed by cleaning. Compare with the same numbers on our example session.
- High-frequency power (above ~8 Hz) should drop sharply after correction (`test_spectral_analysis.py`).
- Overlay a few hundred frames on the video, especially around occlusions and exits; TRACE-net outputs a complete skeleton even when the image is ambiguous, so visual checks matter.
