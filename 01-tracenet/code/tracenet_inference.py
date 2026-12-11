# tracenet_inference.py -- correct raw vision tracks with a trained TRACE-net model.
#
# For each session:
#   1. clean the raw tracks with the heuristic rules (heuristic_cleaning.py), here with a stricter
#      confidence threshold than in training (0.5). Inference always uses CLEANED tracks (raw inputs
#      in training only make the model robust to mistakes the cleaning misses);
#   2. estimate the animal's body size from 100 random windows (used to scale the noise that fills
#      missing points);
#   3. run the network on every window of WINDOW_FRAMES frames, one frame apart. Missing points are
#      filled with the frame's centre plus noise and flagged as missing; windows with too few points
#      are skipped;
#   4. average the overlapping outputs (each window loses 3 frames at each end), weighting each window
#      by the fraction of points it had. Frames with total weight below MIN_WEIGHT are left empty (NaN),
#      e.g. when the animal is out of view.
# Output: <RESULTS_FOLDER>/<experiment>/<video> coordinates.pkl, float16 (frames x keypoints x 2), pixels.
#
# Adapted from ../original_code/pointnet_inference.py (the code used for the paper; "PointNet" was
# TRACE-net's working name). The steps and numbers are unchanged. Missing points are filled with random
# noise, from SEED. Windows are run one at a time; the network scales each clip separately (see
# tracenet_architecture.py), so batching windows would give the same results up to rounding.
#
# Run line by line / chunk by chunk (e.g. RStudio), or from the command line:
#     python tracenet_inference.py --RAW_TRACKING_FOLDER path/to/raw_vision --RESULTS_FOLDER path/to/tracenet

import os
import sys
import time
import json
import pickle as pkl
import numpy as np
import torch

# ======================================================================
# Settings
# ======================================================================
# The UPPER_CASE names below are this script's settings. The values written here are defaults:
#  - from the command line, --NAME value replaces any of them (read by tracenet_utils.override_settings);
#  - running line by line (e.g. RStudio), edit them here. Paths left '' must be filled in.

MODEL_WEIGHTS = ''            # TRACE-net checkpoint; '' = 01-tracenet/models/tracenet.pt
RAW_TRACKING_FOLDER = ''      # raw vision tracks, as read by tracenet_data.list_sessions (required)
RESULTS_FOLDER = ''           # where corrected tracks are written (required)
ONLY_SESSIONS = ''            # comma-separated text that session paths must contain; '' = all
OVERWRITE = False             # False: skip sessions that already have results
FRAME_RANGE = ''              # e.g. '10000,10600' to correct only those frames (for tests); '' = all

# Inference (original values)
CLEAN_CONF = 0.5              # cleaning: points below this confidence are removed (training used 0.35)
CLEAN_HIGH_CONF = 0.5         # cleaning: points above this define what is normal
INPUT_CONF = 0.35             # network input: points below this confidence count as missing
WINDOW_FRAMES = 24            # frames per window (~1 s at 25 frames/s; keep the time span at other frame rates)
MIN_WEIGHT = 1.5              # frames covered by less total window weight than this are left empty
SCALE_WINDOWS = 100           # random windows used to estimate body size

# Running
SEED = 0                      # random seed (noise filling missing points; body-size windows)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# The 01-tracenet/code folder (this file's folder). Found automatically when this file is run;
# when running line by line, set it by hand.
CODE_FOLDER = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else ''

# ======================================================================
# Setup
# ======================================================================

if not CODE_FOLDER:
    raise ValueError('Set CODE_FOLDER (in Settings) to the 01-tracenet/code folder of this repository')
sys.path.insert(0, CODE_FOLDER)
import tracenet_settings as S
import tracenet_data
from heuristic_cleaning import clean_tracks
from tracenet_architecture import PointCorrectionNet
import tracenet_utils
from tracenet_utils import num, fill_nan_gaps

tracenet_utils.override_settings(globals())   # command-line options, if any
tracenet_utils.require(globals(), ['RAW_TRACKING_FOLDER', 'RESULTS_FOLDER'])
MODEL_WEIGHTS = MODEL_WEIGHTS or os.path.join(os.path.dirname(CODE_FOLDER), 'models', 'tracenet.pt')
if not os.path.exists(MODEL_WEIGHTS):
    raise FileNotFoundError(f'No model at {MODEL_WEIGHTS}: train one, put it there, or set MODEL_WEIGHTS')
np.random.seed(SEED)


def estimate_body_size(xy_coordinates, confidence, model_frames):
    """Mean body size (spread of the core points) over random windows (original computation)."""
    nframes = len(xy_coordinates)
    sd_list = []
    for i in range(SCALE_WINDOWS):
        start = np.random.choice(nframes - model_frames)
        stop = start + model_frames
        xy = xy_coordinates[start:stop].copy()
        conf = confidence[start:stop]

        xy[conf < 0.5] = np.nan

        missing = np.isnan(xy[...,0])
        num_present = (~missing).sum()
        if num_present > (model_frames * S.N_KEYPOINTS * 0.25):

            core = xy[:, S.CORE_INDEX, :]
            valid = ~missing[:,S.CORE_INDEX]
            good_frames = valid.sum(axis=1) >= 4

            vx = np.nanvar(core[...,0], axis=1)
            vy = np.nanvar(core[...,1], axis=1)
            frame_std = np.sqrt(vx + vy)
            std = np.median(frame_std[good_frames])

            sd_list.append(std)

    return np.nanmean(sd_list)


def prep_input(xy_coordinates, confidence, f, model_frames, std, conf_thresh=0.35):
    """One window starting at frame f, prepared as in the original: missing points filled with the
    frame's centre (interpolated over frames) plus noise. Returns None if too few points, else
    (coordinates, mask of valid points, window weight = fraction of core points present)."""
    start = f
    stop = start + model_frames
    xy = xy_coordinates[start:stop].copy()
    conf = confidence[start:stop].copy()

    missing = (conf < conf_thresh) | np.isnan(xy[...,0])
    xy[missing] = np.nan

    noise = np.random.normal(0, std, xy.shape)

    num_present = (~missing[:,S.CORE_INDEX]).sum()
    num_per_frame = np.sum(~missing[:,S.CORE_INDEX], axis=1)
    num_valid_frames = (num_per_frame > 3).sum()

    if num_present < (model_frames * 3) or num_valid_frames < model_frames / 2:
        return None, None, None

    com = np.nanmean(xy[:,S.CORE_INDEX], axis=1)
    notnan_com = ~np.isnan(com[:,0])
    validt = np.where(notnan_com)[0]
    t0,t1 = validt[0], validt[-1]
    gap0 = t0
    gap1 = model_frames - t1

    first = com[notnan_com][0]
    last = com[notnan_com][-1]

    dcom_dt = (last - first) / (t1 - t0)

    com[0] = first - dcom_dt * gap0
    com[-1] = last + dcom_dt * gap1
    for d in [0,1]:
        com[:,d] = fill_nan_gaps(com[:,d])

    xy[missing] = (com[:,None,:] + noise)[missing]

    # (The original divided by 14 keypoints while counting only the 12 core points; kept.)
    prop_present = num_present / model_frames / S.N_KEYPOINTS

    return xy, ~missing, prop_present

# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------

checkpt = torch.load(MODEL_WEIGHTS, map_location=DEVICE)
trained = checkpt.get('tracenet_settings', {})       # stored by tracenet_training.py; absent in original checkpoints
if 'keypoint_names' in trained and list(trained['keypoint_names']) != S.KEYPOINT_NAMES:
    raise ValueError(f"The model was trained with keypoints {trained['keypoint_names']}, "
                     f"but config.yaml lists {S.KEYPOINT_NAMES}")
model_dim = trained.get('model_dim', S.MODEL_DIM)
max_frames = trained.get('max_frames', S.MAX_FRAMES)
pointnet = PointCorrectionNet(frame_emb_dim=model_dim, mlp_middle_dim=model_dim, mix_dim=model_dim,
                              max_frames=max_frames, npoints=S.N_KEYPOINTS).to(DEVICE)
pointnet.load_state_dict(checkpt['model_state_dict'])
pointnet.eval()
if 'free_points' in trained and trained['free_points'] != S.FREE_POINTS:
    print(f"Note: the model was trained with free points {trained['free_points']}; "
          f"tracenet_settings.py now lists {S.FREE_POINTS}")
print(f'Model: {MODEL_WEIGHTS} (width {model_dim}) on {DEVICE}')

# ======================================================================
# Correct every session
# ======================================================================

sessions = tracenet_data.list_sessions(RAW_TRACKING_FOLDER)
if ONLY_SESSIONS:
    sessions = [s for s in sessions if any(k.strip() in s for k in ONLY_SESSIONS.split(','))]
print(f'{len(sessions)} sessions')
model_frames = WINDOW_FRAMES
trim = 3      # the network loses 3 frames at each end of a window

for session in sessions:

    save_path = tracenet_data.output_path(session, RAW_TRACKING_FOLDER, RESULTS_FOLDER)
    name = os.path.relpath(session, RAW_TRACKING_FOLDER)
    if os.path.exists(save_path) and not OVERWRITE:
        print(f'{name}: results already exist, skipped')
        continue

    # 1. Clean
    xy_raw, confidence = tracenet_data.read_tracks(session)
    xy_coordinates = clean_tracks(xy_raw, confidence, S.CORE, S.idx(S.EMERGE_POINT), S.MIN_CONFIDENT_FRAMES,
                                  conf_thresh=CLEAN_CONF, high_conf_thresh=CLEAN_HIGH_CONF)
    if xy_coordinates is None:
        print(f'{name}: skipped (the animal did not come out)')
        continue
    nframes = len(xy_coordinates)

    # 2. Body size
    avg_std = estimate_body_size(xy_coordinates, confidence, model_frames)

    # 3. Windows, one frame apart, one per network call
    first, last = (0, nframes) if not FRAME_RANGE else map(int, FRAME_RANGE.split(','))
    last = min(last, nframes)
    accumulated_xy = np.full((nframes, S.N_KEYPOINTS, 2), 0.0, dtype=np.float32)
    sum_counter = np.full((nframes), 0.0, dtype=np.float32)
    tic = time.time()
    starts = range(max(first - model_frames + trim + 1, 0), min(last - trim, nframes - model_frames))
    for f in starts:
        xy, valid, w = prep_input(xy_coordinates, confidence, f, model_frames, avg_std * 1, INPUT_CONF)

        if xy is not None:
            xy_input = torch.tensor(xy, device=DEVICE, dtype=torch.float32)[None]
            input_mask = torch.tensor(valid, device=DEVICE, dtype=torch.float32)[None]
            with torch.no_grad():
                xy_output = pointnet(xy_input, input_mask)
            xy_output = num(xy_output[-1][0])

            # 4. Weighted average of overlapping outputs
            start = f + trim
            stop = start + model_frames - 2 * trim
            accumulated_xy[start:stop] += xy_output * w
            sum_counter[start:stop] += w

        if f % 1000 == 0:
            print(f'  window {f} of {nframes}')

    toofew_pts = sum_counter < MIN_WEIGHT
    sum_counter[toofew_pts] = np.nan
    new_xy = accumulated_xy / sum_counter[:,None,None]
    if FRAME_RANGE:
        new_xy[:first] = np.nan
        new_xy[last:] = np.nan

    t = time.time() - tic
    print(f'{name}: done in {t:.0f} s ({t / max(len(starts), 1) * 1000:.0f} ms per window), '
          f'{np.isnan(new_xy[first:last, 0, 0]).mean():.0%} of frames empty')

    # Save
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as file:
        pkl.dump(new_xy.astype(np.float16), file)
    tracenet_utils.save_json(save_path.replace(' coordinates.pkl', ' tracking_info.json'), {
        'session': session, 'frames_corrected': [first, last], 'model': MODEL_WEIGHTS,
        'keypoint_names': S.KEYPOINT_NAMES, 'body_size_px': float(avg_std),
        'settings': {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, bool))}})
