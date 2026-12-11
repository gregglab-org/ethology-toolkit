# 01-tracenet — correcting keypoint tracks

TRACE-net corrects the raw keypoint tracks from `00-vision`: identity swaps, mirror-image bodies, jumps, jitter and missing points.

**How it corrects:** it works on coordinates only. Looking at a window of frames, it moves every point using the distances between all points within and across frames. So it doesn't depend on where the animal is, which way it faces, or how large it appears.

**How it learns:** it is self-supervised, so no hand labels are needed.

1. Raw tracks are cleaned with fixed rules (`heuristic_cleaning.py`), and the cleaned points become the targets.
2. The inputs are the same clips, made worse with synthetic errors (`augmentation.py`) and optionally with the real errors that cleaning removed.
3. The network learns to undo the errors.

The code used for the paper and its detailed notes are in `original_code/`, including a full description of the architecture (`TRACEnet_architecture_description.md`); TRACE-net is called "PointNet" there. The tests behind the paper's TRACE-net figures are in `benchmarking/`.

## Quick start

```
python code/tracenet_training.py  --RAW_TRACKING_FOLDER path/to/raw_vision
python code/tracenet_inference.py --RAW_TRACKING_FOLDER path/to/raw_vision --RESULTS_FOLDER path/to/tracenet
```

`path/to/raw_vision` is the output folder of `00-vision/code/inference.py`. Models are saved to, and read from, `models/`.

## Settings and paths

- Each script starts with a block of UPPER_CASE settings. The values written there are defaults.
  - **Command line:** `--NAME value` replaces any of them.
  - **Line by line** (e.g. RStudio): edit the block.
- Data paths are empty and must be supplied.
- `CODE_FOLDER` is found from the script's location. Running line by line, set it to this `code/` folder.
- Keypoint-specific and data-size settings are in `code/tracenet_settings.py`.
- Both scripts run in a single process, so they can be started directly from the command line on any system.

## Files

| File | Contents | Edit for new data? |
|---|---|---|
| `../config.yaml` | Keypoint names in order, optional `mirror_pairs` (shared by all stages) | **Yes**, for another keypoint set |
| `code/tracenet_settings.py` | Every keypoint-specific choice, by name; data-size settings; model size; clip lengths | **Yes**, for another keypoint set, animal size, frame rate or session length |
| `code/tracenet_data.py` | Finding sessions, reading raw tracks, naming output files | **Yes**, for another file layout |
| `code/heuristic_cleaning.py` | Rule-based cleaning (arrays in, arrays out) | No |
| `code/augmentation.py` | Synthetic errors and training batches | No |
| `code/tracenet_architecture.py` | The network (`PointCorrectionNet`) and loss (`layer_loss`) | No |
| `code/tracenet_training.py` | Training | Settings only |
| `code/tracenet_inference.py` | Correcting tracks with a trained model | Settings only |
| `code/tracenet_utils.py` | Gap filling, command-line settings, saving files | No |
| `original_code/` | The original code as run for the paper, unchanged, with its README and architecture description | No |
| `benchmarking/` | The original benchmark tests (Fig. 2D–I, S1) and the weak vision models they used, unchanged; see its README | Paths only |
| `models/` | Trained models | Put downloaded weights here |

## File formats

These are the formats our default `tracenet_data.py` reads and the scripts write. For other layouts, change `tracenet_data.py` so that it returns the same arrays.

### Inputs

**Raw tracks** (`RAW_TRACKING_FOLDER`): the output of `00-vision/code/inference.py`.

```
RAW_TRACKING_FOLDER/<experiment>/<video>/xy_coordinates.pkl    # float16, frames x keypoints x 2, pixels, NaN = not tracked
                                         confidence.pkl        # float16, frames x keypoints, about 0-1
```

- `read_tracks` returns the coordinates as `float32`, plus the confidences.
- Keypoints must be in the `config.yaml` order.
- Sessions are whole videos. Ours are ~45,000 frames; the emergence check (`MIN_CONFIDENT_FRAMES`) assumes that length.
- Empty session folders are skipped.
- Tracks from another tracker work if converted to these arrays. Without confidences, use 1 for detected points and 0 for missing ones.

**`config.yaml`** (top of the repository): keypoint names in order, optional `mirror_pairs`; see `00-vision/README.md`. `tracenet_settings.py` refers to keypoints by these names.

### Outputs

**Corrected tracks** (`tracenet_inference.py`), in `RESULTS_FOLDER/<experiment>/`:

| File | Content |
|---|---|
| `<video> coordinates.pkl` | pickled NumPy `float16` array, frames × keypoints × 2, video pixels. NaN for frames with too little tracking to correct (e.g. the animal out of view), and the first and last ~5 frames, which too few windows overlap. There is no confidence file. |
| `<video> tracking_info.json` | session, frames corrected, model, keypoint names, estimated body size (px), all settings |

**Models** (`models/`): PyTorch files holding a dict.

- `model_state_dict` and `optimizer_state_dict` (as in the original code).
- Added by the training script: `step`, `losses`, `val_history`, `tracenet_settings` (keypoint names, free points, spine, loss and swap weights, Huber threshold, model size, maximum clip length), `training_settings`.

Inference takes the model size and keypoint names from `tracenet_settings` when present.

**Training records:**

- `tracenet_sessions.json`: lists of the session folders used for `train` and `validation`.
- `tracenet_loss.png`.

---

## Heuristic cleaning

For each session, cleaning learns what is normal from the confidently tracked points. It then repeatedly removes, in each frame, the point that most violates one of these:

- the distance between two points is far outside its usual range;
- a triangle of three body points has the wrong handedness (a mirror-image body);
- a point jumps between frames.

**Free points** (ours: tail centre and tip) can't vote other points out, and are left out of the triangle checks.

A session is skipped if `EMERGE_POINT` (the nose) is confidently tracked in fewer than `MIN_CONFIDENT_FRAMES` frames, because the animal probably never came out. Cleaning takes about 2 s per 30-minute session.

## Training

```
python code/tracenet_training.py --RAW_TRACKING_FOLDER path/to/raw_vision [--SETTING value ...]
```

- **Raw tracks:** use the output of the vision model you'll correct; the network learns that model's typical errors.
- **Raw inputs:** `RAW_INPUT_FRACTION` (default 0.5) is the fraction of clips whose input keeps the points cleaning removed, so the network sees the vision model's real mistakes. **0 reproduces the paper's training.**
  - Only points with confidence ≥ 0.35 are kept.
  - Targets are always the cleaned points, so removed points have no target there.
  - Each clip's body size is measured on its cleaned version.
- **Held-out sessions:** `VAL_FRACTION` (default 0.1) holds out whole sessions for validation, on a fixed set of batches; 0 trains on all sessions.
- **Memory:** all training sessions are cleaned and kept in memory. For datasets too large for memory, `SESSIONS_IN_MEMORY` keeps a subset and swaps in another session every `REFRESH_EVERY` steps.
- **Outputs** (every `SAVE_EVERY` steps, in `SAVE_FOLDER`, default `models/`):
  - `tracenet.pt`: latest;
  - `tracenet_best.pt`: lowest validation loss;
  - `tracenet_loss.png`;
  - `tracenet_sessions.json`: training and validation sessions.

  Checkpoints store the step count, loss history and all settings.
- **Resume** with `RESUME_FROM`. Checkpoints from the original code have no step count, so set `WARMUP_STEPS 0` to keep their learning rate rather than restarting the warm-up.
- **Pilot first:** `--STEPS 200 --SAVE_EVERY 100`.
- **Speed:** about 2 s per step on a CPU; a GPU is much faster.
- **Training settings** (the defaults, from the original):

  | Setting | Value |
  |---|---|
  | Steps | 200,000 |
  | Batch size | 16 clips |
  | Clip length | 24 frames (75% of batches) or 32 frames |
  | Input points | confidence ≥ 0.35 |
  | Target points | confidence ≥ 0.65 |
  | Learning rate | 0 → 2e-4 over 3,000 steps, then ×0.95 every 25,000 steps (Adam) |
  | Gradient clipping | norm 1, then 0.25 after 1,000 steps |
  | Loss | mean over the 5 output stages, plus the last stage again |
  | Loss terms per stage | position (Huber), weight 1; rigid distances, 1/25; smooth motion, 1/50 |

  Augmentation, applied to the inputs only:
  - identity swaps (75% of clips);
  - mirrored frames (50%);
  - deletion of a half-plane (25%), a run of frames (1/3) or scattered points (50%);
  - large correlated errors (50%);
  - jitter (50%).

## Inference

```
python code/tracenet_inference.py --RAW_TRACKING_FOLDER path/to/raw_vision --RESULTS_FOLDER path/to/tracenet
```

**Model:** `models/tracenet.pt` by default; set `MODEL_WEIGHTS` for another file. The network's size comes from the checkpoint when it is stored there. Stored keypoint names must match `config.yaml`.

**Steps** (from the original; the values are settings at the top of the script):

1. **Clean** the raw tracks, with a confidence threshold of 0.5. Inference always uses cleaned tracks; raw inputs are for training only.
2. **Estimate the body size** from 100 random 24-frame windows. It scales the noise that fills missing points.
3. **Correct** every 24-frame window, one frame apart.
   - Missing points (confidence < 0.35, or removed by cleaning) are filled with the frame's centre plus noise and flagged.
   - A window is skipped if it has fewer than 3 core points per frame on average, or if fewer than half its frames have more than 3.
4. **Average** the overlapping outputs. Each window loses 3 frames at each end, and is weighted by the share of its points present. Frames with total weight below 1.5 are left empty, e.g. when the animal is out of view.

**Output:** `<RESULTS_FOLDER>/<experiment>/<video> coordinates.pkl`, float16, frames × keypoints × 2, pixels. A `<video> tracking_info.json` beside it records the model, body size and settings.

**Options:**

- `SEED`: random seed;
- `FRAME_RANGE`: correct part of a session, for tests;
- `OVERWRITE`: redo sessions that already have results.

**Speed:** windows run one per network call: about 35 ms per window on a CPU, so about 25 minutes per 30-minute session. A GPU is much faster. With per-clip distance scaling (see "Differences"), batching windows would give the same results up to rounding.

To check the result by eye, use `00-vision/code/make_tracking_video.py` with `TRACKS` set to a `coordinates.pkl` file.

---

## Adapting to new data

- **Keypoint set:** edit `config.yaml`, then review `tracenet_settings.py`; each name there must exist in the config.
  - **Free points:** points that move freely or are unreliable.
  - **Spine:** front to back, used to mirror examples.
  - **Rigid pairs:** points whose distance hardly changes.
  - **Swap weights:** higher for pairs the vision model confuses.
  - **Mirror pairs:** check `LEFT_RIGHT_PAIRS`.

  The network size follows the keypoint count.
- **Animal size in pixels:** noise, losses and cleaning are relative to body size or to each session's own statistics. The exception is `HUBER_PX` (25 px for our mice, about half a body length); scale it.
- **Frame rate:** clip lengths count frames (24/32 at 25 frames/s). Keep the time span: change `CONTEXT_FRAMES`, keep `MAX_FRAMES` at least the longest clip, and match `WINDOW_FRAMES` in `tracenet_inference.py`. The time-chunk deletion in `augmentation.py` (on average 3 frames) also counts frames.
- **Session length:** `MIN_CONFIDENT_FRAMES` (10,000 of ~45,000) counts frames. Scale it, or set it to 0 if the animal is always in view.
- **File layout:** edit `list_sessions`, `read_tracks` and `output_path` in `tracenet_data.py`.
- **Tracks without confidences:** give detected points confidence 1 and missing ones 0.

---

## Relation to the paper's code

`original_code/` is the code that made the paper's corrected tracks. With default settings, `code/` cleans tracks, builds training batches and computes the loss in the same way, and the lab's weights load unchanged (14 keypoints). Differences:

- **Distance scaling:** the network divides distances by each clip's own mean within-frame distance; the original divided by one mean over the whole batch, so a clip's result depended on the other clips in its batch. With one clip per call, as in inference, the two are identical. Training batches are scaled per clip, so a model trained here is not trained exactly as the paper's.
- **Raw inputs in training:** `RAW_INPUT_FRACTION` defaults to 0.5; 0 reproduces the paper's training.
- **Seed:** inference fills missing points with random noise, now from `SEED`. Runs with different seeds differ slightly (90% of positions within 0.06 px).
