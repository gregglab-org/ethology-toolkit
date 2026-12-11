# 00-vision — keypoint tracking from video

Two networks track an animal's keypoints in top-down video:

1. **Localizer:** finds the animal in a small, downsampled view of the arena (3-frame input).
2. **Keypoint model:** places each keypoint in a crop around the animal (17-frame input at inference, 19 in training).

Both are U-Nets that output a heat map per point. The lab's original code and its detailed notes are in `original_code/`.

## Quick start

```
python code/run_training.py localizer --LABEL_FOLDER path/to/labels
python code/run_training.py keypoint  --LABEL_FOLDER path/to/labels
python code/inference.py --VIDEO_FOLDER path/to/videos --LANDMARK_FOLDER path/to/landmark_labels --RESULTS_FOLDER path/to/tracks
python code/make_tracking_video.py --VIDEO path/to/video.mp4 --TRACKS path/to/tracks/.../xy_coordinates.pkl
```

Trained models are saved to, and read from, `models/`. Downloaded weights go there too; see `models/README.md`.

## Settings and paths

- Each script starts with a block of UPPER_CASE settings. The values written there are defaults.
  - **Command line:** `--NAME value` replaces any of them.
  - **Line by line** (e.g. RStudio): edit the block.
- Data paths are empty (`''`) and must be supplied; a script stops with a message naming any that are missing.
- Model paths default to `models/`.
- `CODE_FOLDER` is found from the script's location. Running line by line, set it to this `code/` folder.

## Files

| File | Contents | Edit for new data? |
|---|---|---|
| `../config.yaml` | Keypoint names in order, skeleton lines, optional `mirror_pairs` (shared by all stages) | **Yes**, for another keypoint set |
| `code/data_source.py` | Our file layout. Training: `read_labels`, `load_frames`. Inference: `list_videos`, `read_landmark_labels`, `absent_position`, `frame_to_gray`. The docstring specifies each output. | **Yes**, for another file layout or setup |
| `code/crop_settings.py` | Crop position and size, and network input size, for both models. Our defaults, plus a full-frame localizer and a fixed-width keypoint crop. | **Yes**, for another camera, arena or animal size |
| `code/partition.py` | Train/validation/test split by video (or by run of consecutive labelled frames); saved as `split.json` and reused | Only to group differently (e.g. by animal) |
| `code/skeleton.py` | Reads `config.yaml` (or the file named in the environment variable `KEYPOINT_CONFIG`). Mirror pairs come from names containing `left`/`right` unless `mirror_pairs` is given. | No |
| `code/localizer/`, `code/keypoint/` | Dataset, architecture and training script for each model | Training settings only |
| `code/run_training.py` | Command-line launcher for training (see "Training") | No |
| `code/training_utils.py` | Command-line settings, data loaders, evaluation, checkpoints, loss plot | No |
| `code/inference.py` | Tracks videos with both models | Settings only |
| `code/make_tracking_video.py`, `code/drawing.py` | Draws keypoints and skeleton lines on video, for any keypoint set | Settings only |
| `code/utils.py` | Helper functions | No |
| `models/` | Trained models | Put downloaded weights here |
| `original_code/` | The original code as run for the paper, unchanged, with its README (method background, line-by-line settings, known issues) | No |

## File formats

These are the formats our default `data_source.py` reads and the scripts write. For other formats, change `data_source.py` so that it returns the same Python objects (described in its docstring).

### Inputs

**`config.yaml`** (top of the repository):

```yaml
keypoints: [nose, head_center, ear_left, ear_right, neck, body_left, body_middle, body_right,
            hip_left, hip_middle, hip_right, tail_base, tail_center, tail_tip]   # order = label and output order
skeleton:                      # lines to draw: each a list of keypoint names, joined in order
  spine: [nose, head_center, neck, body_middle, hip_middle, tail_base, tail_center, tail_tip]
  left:  [nose, ear_left, body_left, hip_left, tail_base]
  # ...
mirror_pairs: [[ear_left, ear_right], ...]   # optional; otherwise found from names with left/right
```

**Labelled frames** (`LABEL_FOLDER`):

```
LABEL_FOLDER/
  finished_labels/<experiment>/<video folder>/      # folder name contains "Trial <n> arena <m>"
      labels.csv
      img<frame>.png                                # labelled frames AND unlabelled neighbours
  landmark_labels/<experiment>/<any name>.csv       # arena landmarks, one row per video
  old_labeled_data/<video folder>/...               # optional, same layout (older 5xFAD labels)
```

- `labels.csv`: two header rows, then one row per labelled frame. Coordinates are in video pixels; an empty cell means the point is not labelled (e.g. hidden). Rows with no labels at all are ignored.
  ```
  filename,nose,nose,head_center,head_center,...,tail_tip,tail_tip
  ,x,y,x,y,...,x,y
  img4503.png,187.61,226.30,187.87,236.66,...,,
  ```
  Keypoints must be in the `config.yaml` order.
- `img<frame>.png`: grayscale `uint8`, the video frame size (ours 400 × 300 or 512 × 384), named by frame number.
  - Each labelled frame needs its neighbours on disk: 9 frames on each side for the keypoint model (19-frame input), 1 for the localizer.
  - Our folders hold runs of about 15 consecutive labelled frames, plus 10 unlabelled frames on each side.
- Landmark CSV: DeepLabCut format. Three header rows (`scorer`, `bodyparts`, `coords`), then one row per video.
  - The third column is an image name containing "Trial <n> arena <m>"; then x, y per landmark.
  - Ours: `pot1`–`pot4`, `circle1`–`circle3` (three points on the arena wall, which define the arena circle used for cropping), `entrance_left`, `entrance_right` (tunnel). Empty cells are allowed.
  ```
  scorer,,,jared,jared,...
  bodyparts,,,pot1,pot1,pot2,pot2,...,circle1,circle1,...,entrance_left,entrance_left,entrance_right,entrance_right
  coords,,,x,y,x,y,...
  <project>,<folder>,Trial     1 arena1.png,109.07,175.68,137.74,84.19,...,186.54,230.61,,
  ```

**Videos** (`VIDEO_FOLDER`):

- Layout: `VIDEO_FOLDER/<experiment>/<video>.mp4`, with the name containing "Trial <n> arena <m>". Experiments whose name contains `5xFAD` are skipped.
- One animal per video, top-down view. Ours: 25 frames/s, ~30 min, grayscale stored as three identical colour channels; the first channel is used (`frame_to_gray`).
- Landmarks are matched to videos by (experiment, trial, arena).

### Outputs

**Tracks** (`inference.py`), in `RESULTS_FOLDER/<experiment>/<video name without .mp4>/`:

| File | Content |
|---|---|
| `xy_coordinates.pkl` | pickled NumPy `float16` array, frames × keypoints × 2 (x, y in video pixels). NaN where nothing was tracked: the first and last 8 frames, and frames whose crop centre could not be placed. |
| `confidence.pkl` | pickled NumPy `float16` array, frames × keypoints: heat-map peak height per point, about 0–1. Low values mean the point is unreliable or absent. TRACE-net uses only points ≥ 0.35. |
| `tracking_info.json` | models used, keypoint names, localizer crop (centre, size, input size), keypoint crop (width, input width), all settings |

Read the arrays with `pickle.load(open(path, 'rb'))`.

**Models** (`models/`): PyTorch files holding a dict.

- `model_state_dict` and `optimizer_state_dict` (as in the original code).
- Added by the training scripts: `step`, `losses` (training loss per step), `val_history` (step, validation loss), `crop_settings_source` (the text of `crop_settings.py`), `keypoint_names`.

**Training records:**

- `split.json`: `split_by` (`video` or `run`), `seed`, and the held-out groups under `val` and `test`. Each group is a video key `[experiment, trial, arena]`; for runs, the first frame is appended.
- `<name>_test.json`: test-set loss and mean accuracy measures.
- `<name>_loss.png`.

---

## Crops and network input sizes

The reasons behind the numbers matter more than the numbers themselves:

1. **Every network input side must be a multiple of 8.**
   - Both networks halve the image three times and double it back, joining layers of the same size.
   - A side that isn't a multiple of 8 stops with a shape error.
   - Width and height are independent.
   - `network_size()` in `crop_settings.py` rounds any length to a valid one.
2. **The localizer needs a cheap input in which the animal is still visible:** about 15–25 px long (ours: 17–25 px at 128 × 128).
   - Its crop only trims parts of the frame the animal never enters. Ours is a square of 2.3 arena radii around the round arena.
   - The whole frame (`localizer_crop_full_image`) is a good default for a new setup: it needs no landmarks and handles any frame shape or orientation.
   - Set `LOCALIZER_DOWNSAMPLE` to about the animal's body length in video pixels divided by 20.
3. **The keypoint model needs detail:** its input should be at about the crop's native resolution.
   - The crop is square, centred on the animal, and large enough for any pose plus the localizer's error. Ours is 1.1 arena radii, about 2–3 body lengths.
   - Ours: crops of about 115–176 video pixels across two camera setups, so an input of 144 px (a multiple of 8). The animal spans 40–58 px of it.
4. **Size relative to the animal, not the image.** A camera farther away needs smaller keypoint crops and less localizer downsampling. Scaling by an arena landmark, as our defaults do, handles this when the arena has a fixed physical size.
5. **Inference uses the same settings as training automatically:** each trained model stores the text of `crop_settings.py`, and inference uses that copy.

**Example: a larger arena with a second room, filmed in two orientations.** Use the full-frame localizer, with the animal about 20 px long. Keep the radius-based keypoint crop if the round part is the same physical size as ours; otherwise use `keypoint_crop_fixed` with `KEYPOINT_CROP_PX` at about 2–3 body lengths.

---

## Training

```
python code/run_training.py keypoint --LABEL_FOLDER path/to/labels [--SETTING value ...]
```

- **On Windows, use `run_training.py` from the command line.**
  - Windows starts each data-loading worker by re-running the launched file. Re-running a training script would stop with an error at the data loader; re-running the short launcher is harmless.
  - A training script started directly on Windows loads data without parallel workers instead, and says so.
  - In RStudio, or on Linux/macOS, the scripts can be run directly.
- **Data split:**
  - `VAL_FRACTION` and `TEST_FRACTION` (default 0.1 each) hold out whole videos. Set both to 0 to train on everything.
  - Train both models into the same `SAVE_FOLDER` so they share one split.
- **Outputs** (in `SAVE_FOLDER`, default `models/`):
  - `<name>.pt`: end of run;
  - `<name>_current.pt`: each epoch;
  - `<name>_best.pt`: lowest validation loss;
  - `<name>_loss.png`;
  - `<name>_test.json`: test-set accuracy;
  - `split.json`.
- **Resume** with `RESUME_FROM`.
- **Pilot first:** `--MAX_STEPS 200`, to check the time per step and that the loss falls.
- **Accuracy measures** (in network-input pixels):
  - localizer: distance between the predicted and labelled centre of the animal, and peak confidence;
  - keypoint model: distance per keypoint, and confidence errors for present (`pos_err`) and absent (`neg_err`) points.
- **Original training settings** (the defaults):

  | Setting | Localizer | Keypoint model |
  |---|---|---|
  | Optimizer | Adam, learning rate 1e-4 | same |
  | Batch size | 3 | 2 |
  | Gradient accumulation | 2 batches per step (summed) | same |
  | Pixel noise | SD 0.02 on 75% of batches | same |
  | Loss | `multiframe_MSE` | same |
  | Frames in → out | 3 → 1 | 19 → 3 |
  | Epochs per run | 10 | 5 |

  Our models were trained over repeated runs: about 100,000 steps for the localizer and 400,000 for the keypoint model.
- **Speed:** CPU about 0.7 s (localizer) and 8 s (keypoint model) per step; a GPU is much faster.
- `TRACE_MODEL = False` turns off `torch.jit.trace`, which newer PyTorch versions warn is deprecated.

## Inference

```
python code/inference.py --VIDEO_FOLDER path/to/videos --LANDMARK_FOLDER path/to/landmark_labels --RESULTS_FOLDER path/to/tracks
```

**Models:** `models/localizer.pt` and `models/keypoint.pt` by default; set `LOCALIZER_WEIGHTS` / `KEYPOINT_WEIGHTS` for others. Any trained models work; the training scripts don't need to have been run.

**Consistency with training:**

- **Crop settings:** each model trained here stores its crop settings and keypoint names, and inference uses the stored crop settings.
  - It notes when `crop_settings.py` has changed since training.
  - `USE_SAVED_CROP_SETTINGS = False` uses the current file instead.
  - The lab's original models store none, so `crop_settings.py` is used; its defaults match how they were trained.
  - The stored settings run as Python code when loaded, so use model files only from trusted sources.
- **Keypoints:** the stored names must match `config.yaml`, and the model's output count must match in any case.

**Steps:**

1. **Localizer pass** (3-frame windows): peaks with confidence > 0.5, within 40 localizer-input pixels of their median, give the animal's position.
2. **Clean the position track:**
   - fill gaps of up to 10 frames;
   - place still-missing frames at the "absent" position (ours: the tunnel entrance);
   - delete points more than 25 px from a smoothed track (30-frame window);
   - fill gaps of up to 25 frames.
3. **Keypoint pass:** 17-frame windows cropped around that position, one output frame each. The first and last 8 frames of a video get no keypoints.

These values are settings at the top of the script. Pixel distances suit our mouse size, and frame counts suit 25 frames/s.

**Output per video:** `<RESULTS_FOLDER>/<experiment>/<video>/` contains:

- `xy_coordinates.pkl`: float16, frames × keypoints × 2, pixels, NaN = not tracked;
- `confidence.pkl`: frames × keypoints;
- `tracking_info.json`: models, crops, settings.

**Options:**

- `OVERWRITE`: redo videos that already have results.
- `FRAME_RANGE`: track part of a video, for tests. The first ~30 frames of a range are less reliable, because the position clean-up has less context there.

## Videos with tracking drawn

`code/make_tracking_video.py` draws the keypoints and the `config.yaml` skeleton lines (one colour per line), with frame numbers, enlarged by `SCALE`.

- **Inputs:**
  - raw vision output: `xy_coordinates.pkl`, with `confidence.pkl` found next to it; points below `MIN_CONF` are hidden;
  - TRACE-net output: `<video> coordinates.pkl`.
- **Frame alignment:** the video is read from the start, because jumping to a frame number isn't frame-exact in all compressed video.

---

## Adapting to new data

**File layout** (`data_source.py`; full requirements in its docstring):

- `read_labels` returns two dicts.
  - **Labelled frames:** keyed by a tuple ending in the frame number. Each value is `{'image_folder', 'coords' (keypoints × 2, NaN = unlabelled)}`.
  - **Landmarks:** keyed by the video part of the key; one entry per video.
- **Each video's labelled frames must be consecutive and in frame order.** Otherwise nothing fails, but the neighbouring-frame targets get weight 0.
- `load_frames` returns grayscale `uint8` images of any shape. The frames on each side of every labelled frame must be loadable.
- **Colour video:** convert to grayscale in `load_frames`, and the same way in `frame_to_gray` for inference.

**Keypoint set:**

- Edit `config.yaml`. Check the mirror pairs (`skeleton.LEFT_RIGHT_PAIRS`); without any, mirror augmentation flips only the image.
- The keypoint model's output count follows the config. The localizer outputs one map for the whole animal and doesn't change.
- A new keypoint set needs a newly trained keypoint model.

**Inference setup** (`data_source.py`):

- `list_videos`: the video layout.
- `absent_position`: where an animal out of view is placed. Return `None` if it can't leave the view.
- `frame_to_gray`.
- `read_landmark_labels`: return `{}` and set `LANDMARK_FOLDER = ''` if the crop settings need no landmarks.

Scale the tracking rules at the top of `inference.py` with animal size and frame rate.

**Values inside the dataset classes:**

| Value | Setting |
|---|---|
| Target Gaussian width | 2 video px |
| Rotation | 0–360° |
| Zoom | 0.95–1.05 |
| Mirror | 50% |
| Frame-order reversal | 25% |
| Brightness and contrast | random gain and gamma |
| Keypoint crop offset | SD = crop width / 20 |
| Edge margin | 7 px |

`nframes_input` and `nframes_output` count frames: at another frame rate, keep the time span.

---

## Relation to the paper's code

`original_code/` is the code that made the paper's tracks. With default settings, `code/` builds the same training samples and tracks videos the same way, and the lab's weights load unchanged. Training differs in two ways: it holds out videos for validation and testing (the paper's models were trained on all labels), and it starts from scratch unless `RESUME_FROM` is given.
