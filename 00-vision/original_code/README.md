> **About this folder.** The lab's original vision code, exactly as run for the paper, with its original README below (unchanged). The current code is in `../code/` (see `../README.md`, "Differences from the original code").
> Paths in the README below refer to the original layout: `code/best_vision_model/` is this folder; `code/labeling/` is `labeling/`; `code/other_vision_models/` is `../../01-tracenet/benchmarking/weak_vision_models/`; `mouse_data_utils.py` is in `../../01-tracenet/original_code/`.

# 00-vision — keypoint tracking from video (training and inference)

**Paper:** Methods "Custom vision model for pose estimation", "Landmarks and labels", "Weaker vision models for testing TRACEnet". Supplies the inputs for Fig. 2 and Fig. S1.
**Language:** Python (PyTorch, OpenCV). Training and inference assume a CUDA GPU (`device = 'cuda'`).
**Next stage:** `01-tracenet` (heuristic cleaning + TRACE-net correction).

This README is written for a person or an AI agent who wants to **reproduce** our tracking or **adapt** it to new videos. Read "How the pipeline works" first, then "Reproducing" or "Adapting".

---

## How the pipeline works

Tracking is **top-down in two stages**, both U-Net-style networks that output heatmaps (one image per body point; the peak marks the point, its height is the confidence):

1. **Localizer.** Finds the mouse in a coarse view of the whole arena.
   - Input: 3 consecutive grayscale frames, cropped to a square **2.3 arena radii** wide centred on the arena, resized to **128 × 128**.
   - Output: one heatmap with a bump at every body point.
   - Up to 14 peaks above 0.5 are taken. The mouse's position is the centre of their bounding box after dropping outlying peaks.
2. **Keypoint model.** Places 14 body points precisely.
   - Input: 17 consecutive frames (19 during training), cropped to a square **1.1 arena radii** wide centred on the localizer position, resized to **144 × 144**.
   - The 3D (time) convolutions shrink the time axis, so only the centre frame is output (3 frames in training).
   - Output: 14 heatmaps. Each point is the intensity-weighted mean of a 15 × 15 window around its peak; the peak height is the confidence.

**Arena landmarks drive the geometry.** Every video needs one labeled frame giving:
- three points on the arena wall (`circle1–3`), from which the arena centre and radius are computed (`get_arena_circle`);
- the tunnel entrance (`entrance_left`; `entrance_right` too for 5xFAD-style arenas, see `get_tunnel_center`);
- the four pot centres (used later for zones).

Crop sizes are fixed **fractions of the arena radius**, not pixel sizes. That is why videos at 512 × 384 (arena radius ≈ 160 px) and 400 × 300 (≈ 105 px) both work without changes.

**Labels** were made with model-assisted labeling: runs of ~5–30 consecutive frames were corrected together, using motion to resolve ambiguous frames. The final set is 19,801 frames from 57 videos; about 80% have all 14 points. Multi-frame models need the **neighbouring unlabeled frames** too, so each labeled run is stored with ~10 padding frames on each side.

### Keypoints (fixed order, used everywhere downstream)

| Index | Name | Index | Name |
|---|---|---|---|
| 0 | nose | 7 | body_right |
| 1 | head_center | 8 | hip_left |
| 2 | ear_left | 9 | hip_middle |
| 3 | ear_right | 10 | hip_right |
| 4 | neck | 11 | tail_base |
| 5 | body_left | 12 | tail_center |
| 6 | body_middle | 13 | tail_tip |

Left/right pairs: (2,3), (5,7), (8,10). Midline: 0, 1, 4, 6, 9, 11, 12, 13.

### Scale of the mouse in the training data (measured from the labels)

These ranges matter when judging whether new videos are "like ours":

| Batch | Arena radius (px) | Body length nose→tail base (px, median) | Body / radius | Body length in 144-px keypoint input | in 128-px localizer input |
|---|---|---|---|---|---|
| 24hr_fast | ~105 | 36 | 0.35 | ~45 px | ~19 px |
| 72hr_fast | ~105 | 46 | 0.44 | ~58 px | ~25 px |
| refed | ~162 | 68 | 0.42 | ~55 px | ~23 px |
| 5xFAD | ~158 | 48 | 0.30 | ~40 px | ~17 px |

So the models have seen mice spanning roughly **40–58 px in the keypoint input** and **17–25 px in the localizer input**.

---

## Files

### `code/best_vision_model/` — primary model (used for all reported tracks)

| File | What it does | Notes |
|---|---|---|
| `localizer/localizer_architecture.py` | `LocalizerMultiframeModel`: 2D encoder (24 → 32/64/128 channels), 3D bottleneck merging 3 frames into 1, decoder; output squashed to ~[0, 1]. Also `coords_from_maps_topk` (peak finding with sub-pixel refinement) and `multiframe_MSE` (squared error weighted by 1 + 10 × target, so pixels near a point count more). | Docstrings mention shapes like `(batch, 14, 384, 512)`; these are stale comments, not constraints. |
| `localizer/localizer_dataset.py` | `MouseMultiframeLocalizerDataset`. Reads labels and landmarks, crops 2.3 radii → 128 px, builds one target heatmap as the maximum over all 14 points' bumps (σ = 2 video pixels, rescaled). | Augmentation as for the keypoint dataset (below). |
| `localizer/localizer_training.py` | Training loop: Adam (lr 1e-4), batch 3 with 2-step gradient accumulation (effective 6), 10 epochs per run, model traced with `torch.jit.trace`. | **Resumes from `localizer.pt`** (lines 41–44). Comment those lines out to train from scratch. |
| `keypoint/keypoint_architecture.py` | `KeypointMultiframeModel`: 3D encoder blocks (24 → 32/64/160 channels) that shrink time 17 → 11 frames, four bottleneck blocks, decoder at 96 channels for the centre frame only, 14 output channels (hard-coded at line 194). | |
| `keypoint/keypoint_dataset.py` | `MouseMultiframeKeypointDataset`. Crops 1.1 radii → 144 px around the labeled mouse with a random offset (σ = crop/20) to mimic localizer error. Builds 14 target heatmaps. | See augmentation list below. |
| `keypoint/keypoint_training.py` | Training loop: Adam (lr 1e-4), batch 2 × 2 accumulation (effective 4), 5 epochs per run, Gaussian input noise (σ 0.02) on 75% of batches. | **Resumes from `keypoint.pt`** (lines 64–66). Paper reports ~100k localizer and ~400k keypoint steps in total over several runs. |
| `inference.py` | Runs both models on every video and saves raw tracks. Walks `videos/<batch>/`, looks up landmarks by (batch, trial, arena), runs the two passes, saves `xy_coordinates.pkl` and `confidence.pkl`. | The last block of the file (after saving) is a scratch plotting section; don't run it. |
| `utils.py` | Shared helpers: skeleton drawing, NaN-gap finding and linear filling, moving-average `blur`, `read_label_csv` (our `labels.csv`), `read_DLC_label_csv` (landmark CSVs), `trial_arena_from_name`, `get_arena_circle`, `get_tunnel_center`, `extract_padded_crop`. | |

**Augmentation during training** (both datasets):
- 75% of samples: random rotation (0–360°), zoom 0.95–1.05, and 50% chance of reflection that also swaps left/right point labels;
- resampling with bilinear (75%) or nearest-neighbour (25%) interpolation;
- 25% of clips time-reversed;
- random gamma 0.5–1.5 and gain 0.75–1.5 (max 1.1 for already-bright videos).

### `code/other_vision_models/` — weak benchmark models (Fig. 2D,E only)

Single-frame, ~15× smaller two-stage models, trained on 200 / 500 / 1,000 / 5,000 labeled frames, used only to test TRACE-net on poor input.

| File | What it does | Notes |
|---|---|---|
| `vision_architecture.py` | `SimpleConvModel`: small 2D U-Net, ReLU, additive skip connections. | |
| `vision_dataset.py` | `MouseMultiFrameDataset` (localizer or keypoint crop, set by `crop_type`) and `partition_dataset`, which splits labels into train/validation/test **by whole runs of consecutive frames** (seeded) so near-duplicate frames never leak between sets. | Imports `mouse_data_utils` from `../../01-tracenet/code/`. |
| `vision_localizer_training.py`, `vision_keypoint_training.py` | Train one model per size (`train_count`); validation set ~5,000 frames; up to 100 epochs, stop when validation loss rises 5% above its best. Batch 4. | **They import `from dataset import …` and `from architecture import …`**, the files' old names. Change to `vision_dataset` / `vision_architecture`. Achieved sizes after whole-run splitting: 201, 508, 1,007, 5,008. |
| `vision_model_inference.py` | Same two-pass inference as the primary model, for a chosen `train_size`. Output format identical. | Uses `total_frames` correctly. |

### `code/labeling/`

| File | What it does |
|---|---|
| `config.yaml` | Keypoint names and skeleton (for labeling tools). |
| `munging.py` | Model-assisted labeling. Section 1 picks frames where raw and corrected tracks disagree most, plus random frames, and exports ±7-frame runs as PNGs with pre-filled labels (average of raw and corrected) for correction. Section 2 adds padding frames around labeled runs so multi-frame models can read them. Section 3 converts an older label format. Expects the **old** TRACE-net output format (`accumlated_xy.npy`, `sum_counter.npy`); adapt to the current `coordinates.pkl` if reused. |

---

## Data formats

**Videos:** grayscale (read as BGR by OpenCV; channel 0 is used), top-down, one mouse per video, ~25 frames/s, ~45,000 frames (30 min). Our recordings were split one arena per file, named like `Trial     1 arena1.mp4` (note the run of spaces), in batch folders (`24hr_fast/`, `72hr_fast/`, `refed/`, `5xFAD/`). `trial_arena_from_name` parses names with a case-insensitive regex `trial\s*(\d+)\s*arena\s*(\d+)`.

**Labeled dataset (training input):**
```
<label_base_folder>/
├── finished_labels/<batch>/<video name>/      PNG frames named img<frame>.png + labels.csv
└── landmark_labels/<batch>/CollectedData_<scorer>.csv   one row per video (DeepLabCut format)
```
- `labels.csv` has a two-row header (`filename, nose, nose, head_center, …` then `, x, y, x, y, …`), one row per labeled frame, empty cells for points that are not visible.
- **Every labeled frame needs its neighbours present as PNGs:**
  - keypoint training uses frames −9…+9 around each label;
  - localizer training uses −1…+1;
  - inference uses −8…+8.
- Landmark rows are matched to label folders by (batch, trial, arena) parsed from names. The landmark CSV's image-name column must contain the same "Trial N arenaM" text as the video folder name.

**Weights:** `.pt` files containing `{'model_state_dict', 'optimizer_state_dict'}`. Not in git; see `../models/README.md`.

**Output (per video):** folder `<results>/<batch>/<video name without .mp4>/` with
- `xy_coordinates.pkl` — pickled float16 array `(n_frames, 14, 2)`, pixel x, y in the original video; NaN where no keypoint pass ran.
- `confidence.pkl` — float16 `(n_frames, 14)`, heatmap peak height (roughly 0–1).

Frames before and after the first/last full 17-frame window (8 at each end) are NaN.

---

## Reproducing our tracks

1. Obtain the two primary weight files and the videos and landmark CSVs.
2. In `inference.py`, set `localizer_save_path`, `keypoint_save_path`, `video_base_folder`, `results_base_folder`, `landmark_base_folder` (lines 56–76).
3. The script skips 5xFAD batches (line 98) and picks the tunnel rule from the batch name (line 102):
   - names containing `24hr` or `72hr` → "metabolic": the tunnel point is `entrance_left`;
   - anything else, including `refed` → "5xFAD": the tunnel point is computed from `entrance_left` and `entrance_right`.

   The refed arenas were labeled with both entrance points, so this works. A new batch must be labeled to match whichever rule its folder name triggers.
4. Run on one short video first and time it; the script prints ms per frame.

**Check:** plot a few frames with `plot_mouse_lines` over the image; the fraction of frames with keypoints should be high except while the mouse is in the tunnel. If an original output exists for the same video, the arrays should match to within float16 rounding.

---

## Adapting to new videos

### Decide which situation you are in

| Situation | What to do |
|---|---|
| **Same rigs, camera, lighting, mouse strain** | Use our weights unchanged. You need landmark labels per video and correct paths. |
| **Same kind of setup, different numbers** (top-down grayscale video of one mouse; different resolution, arena size, frame rate or lighting) | Weights may still work if the mouse ends up at a familiar size in the model inputs (table above). Adjust crop sizing and pixel/frame thresholds as below; pilot on a few minutes and inspect overlays. If accuracy is poor, label a few hundred frames from the new videos and fine-tune (resume training from our weights). |
| **Different animal, keypoint set, camera angle, colour, or several animals per video** | Retrain from scratch with new labels (training section below). The architecture and training code are reusable; the trained weights are not. |

### Settings that encode our setup

| Setting | Where | Assumes | How to adapt |
|---|---|---|---|
| Localizer crop = 2.3 arena radii → 128 px | `inference.py` 153; `localizer_dataset.py` 158 | Mouse is 0.30–0.44 of the arena radius, giving 17–25 px in the 128-px input | If the animal is much smaller relative to the field of view (large arena, wide shot), size the crop from **body length** so the animal is ~20 px in the input, or tile/use a larger input. Too small and the localizer cannot see it; too large and it is expensive. |
| Keypoint crop = 1.1 arena radii → 144 px | `inference.py` 154; `keypoint_dataset.py` 146; `vision_dataset.py` 183 | Mouse spans 40–58 px in the 144-px input | Set crop width ≈ body length × 144 / 50 so the animal lands mid-range. |
| Crop centred on the arena circle | `inference.py` 183 | Circular arena, labeled with 3 wall points | Any region of interest works: replace `center, radius` with the centre and a size of your arena or field of view. |
| Tunnel entrance as the "mouse absent" position | `inference.py` 262 | A hiding place the animal leaves the view through | Use the entrance/exit location in your setup, or leave missing frames as NaN. |
| Localizer peak outlier distance 40 px | `inference.py` 212 | Video-pixel scale of our recordings | Scale with body length (≈ 1 body length). |
| Teleport filter: 25 px from a 30-frame moving average; gaps ≤ 10 and ≤ 25 frames filled | `inference.py` 258–275 | ~25 frames/s and our pixel scale | Scale pixels with body length and frames with frame rate. |
| 3-frame localizer / 17-frame keypoint windows | architectures + datasets | ~25 frames/s (17 frames ≈ 0.7 s) | At much higher frame rates, temporally subsample to ~25 frames/s or retrain. Keep the window odd. |
| Grayscale, channel 0 | `inference.py` 183, 298; datasets use `IMREAD_GRAYSCALE` | Infrared grayscale video | For colour video convert to grayscale consistently in training and inference. |
| 14 output channels, keypoint names | `keypoint_architecture.py` 194; `labels_to_14_channels`; `config.yaml` | Our skeleton | Change the channel count and the label reader; retrain. Left/right swap pairs in the reflection augmentation (`flip_handedness`) must match the new skeleton. |
| Confidence threshold 0.5 (localizer) | `inference.py` 208 | Our heatmap calibration | Keep unless retraining changes output calibration. |
| Video/label naming | `trial_arena_from_name`; batch folder loops | "Trial N arenaM", batch folders | Replace the folder walking and name parsing with a mapping from each video to its landmarks. |

### Training a new model (new animal, skeleton or setup)

1. **Label.** Label runs of consecutive frames (5–30) across many videos and conditions, including occlusions and hard poses. Keep ±10 padding frames as PNGs. Label one frame per video with arena landmarks (or the region-of-interest points you choose).
2. **Point the datasets at your folder.** Set `label_base_folder` in the training scripts. Change the number of output channels and the reflection pairs if the skeleton differs.
3. **Check crop scale** using the table above: plot a few dataset samples (`dataset[i]` returns the cropped input and target maps) and confirm the animal is clearly visible and similar in size to ours.
4. **Train from scratch:** comment out the checkpoint loading in both training scripts, then train the localizer (~100k steps) and keypoint model (~400k steps), saving checkpoints regularly. Start with a short run to time it.
5. **Hold out data** by whole runs (`partition_dataset` in `other_vision_models/vision_dataset.py` shows how) to measure error against labels.

---

## Known issues (summary)

- Both primary training scripts resume from an existing checkpoint.
- Weak-model training scripts import modules by old names (`dataset`, `architecture`).
- `munging.py` expects an older TRACE-net output format.
- The tunnel rule in `inference.py` is chosen from the batch folder name, so landmark labeling must match it.
- Paths are hard-coded to the lab's Windows machine throughout.
