# inference.py -- track keypoints in videos with trained localizer and keypoint models.
#
# Adapted from ../original_code/inference.py (the code used for the paper). The tracking is unchanged:
#   pass 1, localizer: 3-frame windows over the whole video; keep peaks with confidence > 0.5
#     and within OUTLIER_NETWORK_PX of their median; the animal's position is the centre of the
#     remaining peaks. Then clean that track: fill gaps up to 10 frames, put the animal at
#     its "absent" position (our tunnel) where still missing, delete points more than
#     TELEPORT_PX from a heavily smoothed track, and fill gaps up to 25 frames.
#   pass 2, keypoint model: 17-frame windows, cropped around the localizer's position,
#     one output frame per window (the middle one).
# Videos, landmarks and the "absent" position come from data_source.py; crops and network input
# sizes come from the crop settings SAVED WITH EACH MODEL (so inference always matches training), or
# from crop_settings.py for the lab's models, which store none.
# Output per video: xy_coordinates.pkl (frames x keypoints x 2,
# pixels, float16; NaN = no detection) and confidence.pkl (frames x keypoints, float16),
# plus tracking_info.json recording the models and settings used.
#
# Run line by line / chunk by chunk (e.g. RStudio), or from the command line:
#     python inference.py --VIDEO_FOLDER path/to/videos --RESULTS_FOLDER path/to/tracks
# (any UPPER_CASE setting below can be given that way). No data-loading workers are used,
# so it can be started directly on any system.

import os
import sys
import time
import json
import types
import pickle as pkl
from collections import deque
import numpy as np
import cv2 as cv
import torch

# ======================================================================
# Settings
# ======================================================================
# The UPPER_CASE names below are this script's settings. The values written here are defaults:
#  - from the command line, --NAME value replaces any of them (read by training_utils.override_settings);
#  - running line by line (e.g. RStudio), edit them here. Paths left '' must be filled in.

# Trained models (files with 'model_state_dict'), from the training scripts or supplied separately.
# '' = 00-vision/models/localizer.pt and keypoint.pt, where the training scripts save by default
# and where downloaded weights should be put.
LOCALIZER_WEIGHTS = ''
KEYPOINT_WEIGHTS = ''

# Data (layout read by data_source.list_videos / read_landmark_labels)
VIDEO_FOLDER = ''             # videos, as read by data_source.list_videos (required)
LANDMARK_FOLDER = ''          # arena landmarks, as read by data_source.read_landmark_labels
                              # ('' = none; only for crop settings that need no landmarks)
RESULTS_FOLDER = ''           # where tracks are written (required)

ONLY_VIDEOS = ''             # comma-separated text that video names must contain, e.g. 'Trial     1 arena1'; '' = all
OVERWRITE = False            # False: skip videos that already have results
FRAME_RANGE = ''             # e.g. '10000,10300' to track only those frames (for tests); '' = whole video

# Which crop settings to use
USE_SAVED_CROP_SETTINGS = True   # True: those stored in each model file (falls back to crop_settings.py
                                 # for models trained with the original code, which stored none)

# Tracking rules (original values). Pixel distances suit our videos, where the mouse body is
# ~40-60 video px long: scale them with the animal's size in a new setup. Frame counts assume
# 25 frames/s: scale them with the frame rate.
LOCALIZER_MIN_CONF = 0.5     # localizer peaks below this confidence are ignored
OUTLIER_NETWORK_PX = 40      # peaks farther than this from the median peak are ignored; measured in the
                             # localizer's input image (ours: ~75 video px, about 1.5 body lengths)
SHORT_GAP = 10               # gaps in the localizer track up to this many frames are interpolated
TELEPORT_PX = 25             # points this many video px from the smoothed track are treated as errors...
SMOOTH_WINDOW = 30           # ...where the smoothing window is this many frames
LONG_GAP = 25                # gaps up to this many frames are interpolated after removing errors

# Running
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# The 00-vision/code folder (this file's folder). Found automatically when this file is run;
# when running line by line, set it by hand.
CODE_FOLDER = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else ''

# ======================================================================
# Setup
# ======================================================================

if not CODE_FOLDER:
    raise ValueError('Set CODE_FOLDER (in Settings) to the 00-vision/code folder of this repository')
sys.path.insert(0, CODE_FOLDER)
import data_source, crop_settings, skeleton, training_utils
from localizer.localizer_architecture import LocalizerMultiframeModel, coords_from_maps_topk
from keypoint.keypoint_architecture import KeypointMultiframeModel
from utils import num, nanrange, blur, fill_nan_gaps

training_utils.override_settings(globals())   # command-line options, if any
training_utils.require(globals(), ['VIDEO_FOLDER', 'RESULTS_FOLDER'])
torch.set_float32_matmul_precision('high')

MODEL_FOLDER = os.path.join(os.path.dirname(CODE_FOLDER), 'models')
LOCALIZER_WEIGHTS = LOCALIZER_WEIGHTS or os.path.join(MODEL_FOLDER, 'localizer.pt')
KEYPOINT_WEIGHTS = KEYPOINT_WEIGHTS or os.path.join(MODEL_FOLDER, 'keypoint.pt')
for path in [LOCALIZER_WEIGHTS, KEYPOINT_WEIGHTS]:
    if not os.path.exists(path):
        raise FileNotFoundError(f'No model weights at {path}: train the models, put downloaded weights '
                                f'in {MODEL_FOLDER}, or set LOCALIZER_WEIGHTS / KEYPOINT_WEIGHTS')

# Network windows in time (fixed by the architectures): 3 frames -> 1 for the localizer,
# 17 frames -> 1 for the keypoint model
NFRAMES_LOCALIZER = 3
NFRAMES_KEYPOINT = 17


def extract_padded_crop(image, center_xy, crop_width):
    """Crop around center_xy; crop_width is one number (square) or (width, height).
    Parts outside the image are zeros. Returns the crop and its top-left corner in the image.
    (Original function, generalised to non-square crops.)"""
    if np.ndim(crop_width) == 0:
        crop_w, crop_h = crop_width, crop_width
    else:
        crop_w, crop_h = crop_width

    height_orig, width_orig = image.shape
    image_crop = np.zeros((crop_h, crop_w))
    xstart = int(center_xy[0] - crop_w / 2)
    ystart = int(center_xy[1] - crop_h / 2)
    xend = xstart + crop_w
    yend = ystart + crop_h

    xy_shift = (xstart, ystart)

    target_xstart = -min(xstart, 0)
    target_xend = crop_w - max(xend - width_orig, 0)
    target_ystart = -min(ystart, 0)
    target_yend = crop_h - max(yend - height_orig, 0)

    xstart, ystart = max(xstart, 0), max(ystart, 0)
    xend, yend = min(xend, width_orig), min(yend, height_orig)

    image_crop[target_ystart:target_yend, target_xstart:target_xend] = image[ystart:yend, xstart:xend]

    return image_crop, xy_shift


def crop_settings_for(checkpoint, name):
    """The crop settings a model was trained with (stored in its checkpoint by the training
    scripts), as a module; or crop_settings.py if none are stored or USE_SAVED_CROP_SETTINGS is False."""
    source = checkpoint.get('crop_settings_source')
    if source is None or not USE_SAVED_CROP_SETTINGS:
        why = 'none stored with the model' if source is None else 'USE_SAVED_CROP_SETTINGS = False'
        print(f'{name}: using crop_settings.py ({why})')
        return crop_settings
    module = types.ModuleType(f'crop_settings_saved_with_{name}')
    exec(compile(source, f'<crop settings saved with {name}>', 'exec'), module.__dict__)
    with open(crop_settings.__file__) as f:
        same = f.read() == source
    print(f'{name}: using the crop settings saved with the model'
          + ('' if same else ' (they differ from the current crop_settings.py)'))
    return module


def load_model(model, path, name):
    checkpoint = torch.load(path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE).eval()
    return model, checkpoint


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------

localizer_model, localizer_checkpt = load_model(LocalizerMultiframeModel(), LOCALIZER_WEIGHTS, 'localizer')
localizer_crops = crop_settings_for(localizer_checkpt, 'localizer')

# The keypoint model's outputs must match the keypoint list in config.yaml
keypoint_checkpt = torch.load(KEYPOINT_WEIGHTS, map_location=DEVICE)
trained_names = keypoint_checkpt.get('keypoint_names')
if trained_names is not None and list(trained_names) != skeleton.KEYPOINT_NAMES:
    raise ValueError(f'The keypoint model was trained with keypoints {trained_names}, '
                     f'but config.yaml lists {skeleton.KEYPOINT_NAMES}')
n_outputs = keypoint_checkpt['model_state_dict']['final_conv.weight'].shape[0]
if n_outputs != skeleton.N_KEYPOINTS:
    raise ValueError(f'The keypoint model has {n_outputs} outputs; config.yaml lists {skeleton.N_KEYPOINTS} keypoints')
keypoint_model = KeypointMultiframeModel(n_keypoints=n_outputs)
keypoint_model.load_state_dict(keypoint_checkpt['model_state_dict'])
keypoint_model.to(DEVICE).eval()
keypoint_crops = crop_settings_for(keypoint_checkpt, 'keypoint model')

# ----------------------------------------------------------------------
# Videos and landmarks
# ----------------------------------------------------------------------

videos = data_source.list_videos(VIDEO_FOLDER)
if ONLY_VIDEOS:
    videos = [v for v in videos if any(s.strip() in v['path'] for s in ONLY_VIDEOS.split(','))]
experiments = sorted(set(v['key'][0] for v in videos))
landmark_labels = data_source.read_landmark_labels(LANDMARK_FOLDER, experiments) if LANDMARK_FOLDER else {}
print(f'{len(videos)} videos to track on {DEVICE}')
if not LANDMARK_FOLDER:
    print('LANDMARK_FOLDER not set: crop settings get no landmarks (our default crops need them)')

# ======================================================================
# Tracking
# ======================================================================

for video in videos:

    result_folder = os.path.join(RESULTS_FOLDER, video['output_name'])
    if os.path.isdir(result_folder) and len(os.listdir(result_folder)) > 0 and not OVERWRITE:
        print(f"{video['output_name']}: results already exist, skipped")
        continue

    landmarks = landmark_labels.get(video['key'])
    if LANDMARK_FOLDER and landmarks is None:
        print(f"{video['output_name']}: no arena landmarks, skipped")
        continue

    vid = cv.VideoCapture(video['path'])
    total_frames = int(vid.get(cv.CAP_PROP_FRAME_COUNT))
    height = int(vid.get(cv.CAP_PROP_FRAME_HEIGHT))
    width = int(vid.get(cv.CAP_PROP_FRAME_WIDTH))
    first, last = (0, total_frames) if not FRAME_RANGE else map(int, FRAME_RANGE.split(','))
    last = min(last, total_frames)
    print(f"{video['output_name']}: {total_frames} frames, {width} x {height} px, tracking frames {first}-{last - 1}")
    tic = time.time()

    # Crops and network input sizes for this video (from the settings each model was trained with)
    loc_center, loc_crop_size, loc_input_size = localizer_crops.localizer_crop((height, width), landmarks)
    # Scale from video pixels to network pixels, for x and y
    localizer_size_ratio = np.array([loc_input_size[0] / loc_crop_size[0], loc_input_size[1] / loc_crop_size[1]])
    keypoint_crop_size, keypoint_input_size = keypoint_crops.keypoint_crop((height, width), landmarks)
    keypoint_size_ratio = keypoint_input_size / keypoint_crop_size

    # --- Pass 1: localizer ---
    # A rough one-point track of the animal, used to place the keypoint model's crops
    frames_deque = deque(maxlen=NFRAMES_LOCALIZER)
    midp_trajectory = np.full((total_frames, 2), np.nan)

    vid.set(cv.CAP_PROP_POS_FRAMES, 0)
    for f in range(last):
        ret, frame_full = vid.read()
        if not ret:
            break
        if f < first:
            continue       # frames are read from the start (exact frame numbers), but not tracked

        frame, xy_shift = extract_padded_crop(data_source.frame_to_gray(frame_full), loc_center, loc_crop_size)
        frame = cv.resize(frame, tuple(loc_input_size))
        frames_deque.append(frame)
        if len(frames_deque) < NFRAMES_LOCALIZER:
            continue

        x = torch.tensor(np.array(frames_deque)[None, None], device=DEVICE, dtype=torch.float32) / 255

        # The localizer has one output map; up to one peak per keypoint, in no particular order
        with torch.no_grad():
            y = localizer_model(x)
            coords, conf = coords_from_maps_topk(y[:,:,0], wsize=3, k_guesses=skeleton.N_KEYPOINTS)
        coords = num(coords[0,0])
        conf = num(conf[0,0])

        # Ignore low-confidence peaks and far outliers
        coords[conf < LOCALIZER_MIN_CONF] = np.nan
        med = np.nanmedian(coords, axis=0, keepdims=True)
        coords[np.linalg.norm(med - coords, axis=1) > OUTLIER_NETWORK_PX] = np.nan

        coords = coords / localizer_size_ratio + xy_shift
        (xmin, ymin), (xmax, ymax) = nanrange(coords, axis=0)
        midp_trajectory[f - NFRAMES_LOCALIZER // 2] = [(xmax + xmin) / 2, (ymax + ymin) / 2]

        if f % 1000 == 0:
            print(f'  localizer: frame {f}')

    # --- Clean the localizer track ---
    for d in range(2):
        midp_trajectory[:,d] = fill_nan_gaps(midp_trajectory[:,d], max_len=SHORT_GAP)

    # Still missing: the animal is somewhere it can't be seen (ours: the tunnel)
    missing = np.isnan(midp_trajectory[:,0])
    absent = data_source.absent_position(landmarks, video['key'])
    if absent is not None:
        midp_trajectory[missing] = np.array(absent)
        smooth_input = midp_trajectory
    else:
        # No hiding place: leave missing frames empty, and smooth an interpolated copy instead
        smooth_input = np.stack([fill_nan_gaps(midp_trajectory[:,d]) for d in range(2)], axis=1)

    # Points far from a heavily smoothed track probably jumped: delete them
    big_blur = np.full_like(midp_trajectory, np.nan)
    for d in range(2):
        big_blur[:,d] = blur(smooth_input[:,d], window=SMOOTH_WINDOW)
    dist = np.linalg.norm(midp_trajectory - big_blur, axis=1)
    midp_trajectory[dist > TELEPORT_PX] = np.nan

    for d in range(2):
        midp_trajectory[:,d] = fill_nan_gaps(midp_trajectory[:,d], max_len=LONG_GAP)
    if FRAME_RANGE:
        midp_trajectory[:first] = np.nan     # frames outside the range were not tracked
        midp_trajectory[last:] = np.nan

    # --- Pass 2: keypoint model ---
    xy_trajectory = np.full((total_frames, skeleton.N_KEYPOINTS, 2), np.nan)
    confidence = np.full((total_frames, skeleton.N_KEYPOINTS), np.nan)
    halfw = NFRAMES_KEYPOINT // 2
    frames_deque = deque(maxlen=NFRAMES_KEYPOINT)

    vid.set(cv.CAP_PROP_POS_FRAMES, 0)
    for f in range(last):
        ret, frame = vid.read()
        if not ret:
            break
        if f < first:
            continue
        frames_deque.append(data_source.frame_to_gray(frame))
        if len(frames_deque) < NFRAMES_KEYPOINT:
            continue

        # Crop centre: the localizer's position at the middle frame (or the window's mean)
        window_midp = midp_trajectory[f - NFRAMES_KEYPOINT + 1:f + 1]
        midp = window_midp[halfw]
        if np.isnan(midp).any():
            midp = np.nanmean(window_midp, axis=0)
        if np.isnan(midp).any():
            continue

        input_frames = []
        for frame in frames_deque:
            frame, xy_shift = extract_padded_crop(frame, midp, keypoint_crop_size)
            input_frames += [cv.resize(frame, (keypoint_input_size, keypoint_input_size))]
        x = torch.tensor(np.array(input_frames)[None, None], device=DEVICE, dtype=torch.float32) / 255

        with torch.no_grad():
            y = keypoint_model(x)
            coords, conf = coords_from_maps_topk(y[:,:,0], wsize=15, k_guesses=1)
        coords = num(coords[0,:,0])
        conf = num(conf[0,:,0])

        xy_trajectory[f - halfw] = coords / keypoint_size_ratio + xy_shift
        confidence[f - halfw] = conf

        if f % 1000 == 0:
            print(f'  keypoint model: frame {f}')

    n_tracked = last - first
    print(f'  done in {time.time() - tic:.0f} s ({(time.time() - tic) / n_tracked * 1000:.0f} ms per frame)')

    # --- Save ---
    os.makedirs(result_folder, exist_ok=True)
    with open(os.path.join(result_folder, 'xy_coordinates.pkl'), 'wb') as file:
        pkl.dump(xy_trajectory.astype(np.float16), file)
    with open(os.path.join(result_folder, 'confidence.pkl'), 'wb') as file:
        pkl.dump(confidence.astype(np.float16), file)
    training_utils.save_json(os.path.join(result_folder, 'tracking_info.json'), {
        'video': video['path'], 'frames_tracked': [first, last],
        'localizer_weights': LOCALIZER_WEIGHTS, 'keypoint_weights': KEYPOINT_WEIGHTS,
        'keypoint_names': skeleton.KEYPOINT_NAMES,
        'localizer_crop': {'center': [float(v) for v in loc_center], 'crop_size': [int(v) for v in loc_crop_size],
                           'input_size': [int(v) for v in loc_input_size]},
        'keypoint_crop': {'crop_width': int(keypoint_crop_size), 'input_width': int(keypoint_input_size)},
        'settings': {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, bool))}})

# --- Look at one frame (run by hand) ---
# import matplotlib.pyplot as plt
# from drawing import plot_skeleton
# f = 10266
# vid.set(cv.CAP_PROP_POS_FRAMES, f); ret, frame = vid.read()
# coords = xy_trajectory[f].copy(); coords[confidence[f] < 0.25] = np.nan
# plt.clf(); plt.imshow(frame[...,0], cmap='gray'); plot_skeleton(coords, color='red', lw=0.5)
# plt.scatter(*midp_trajectory[f]); plt.show()
