# fit_features_pca.py -- step 1: pose features for every window of every session, then standardise them
# and reduce them with PCA.
#
#   1. For each session with enough frames where the animal is present, compute the motif features of
#      every window (motif_features.py) and drop windows with any missing point.
#   2. Standardise each feature (zero mean, unit variance) and fit PCA on all windows together.
#   3. Keep the leading components up to VARIANCE_THRESHOLD of the variance (ours: 22).
# Output (in RESULTS_FOLDER):
#   scale_and_pca_transforms_<W>frame.pkl   {'scaler': StandardScaler, 'pca': PCA}, for labelling later
#   pca_features_<W>frame.npy               the reduced features of all windows (windows x components),
#                                           input to the stability test and the final fit
#   features_info.json                      sessions used, windows, components kept, settings
#
# Memory: all features are held at once (ours: ~7 million windows x 630 features, float32, ~18 GB,
# plus the standardised copy). Try a few sessions first with ONLY_SESSIONS.
#
# Adapted from the feature extraction and PCA section of the lab's original pose_clustering.py;
# the steps and numbers are unchanged.
#
# Run line by line / chunk by chunk (e.g. RStudio), or from the command line:
#     python fit_features_pca.py --TRACKS_FOLDER path/to/tracenet --RESULTS_FOLDER path/to/motifs

import os
import sys
import gc
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ======================================================================
# Settings
# ======================================================================
# The UPPER_CASE names below are this script's settings. The values written here are defaults:
#  - from the command line, --NAME value replaces any of them;
#  - running line by line (e.g. RStudio), edit them here. Paths left '' must be filled in.

TRACKS_FOLDER = ''            # corrected tracks from 01-tracenet, as read by motif_data.py (required)
RESULTS_FOLDER = ''           # where the transforms and reduced features are written (required)
ONLY_SESSIONS = ''            # comma-separated text that track file paths must contain; '' = all
MIN_PRESENT_FRAMES = 5000     # skip sessions with fewer frames where the animal is present (first point used found)
VARIANCE_THRESHOLD = 0.95     # fraction of variance kept by PCA (see the note where it is applied)

# The 03-micro_motifs/code folder (this file's folder). Found automatically when this file is run;
# when running line by line, set it by hand.
CODE_FOLDER = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else ''

# ======================================================================
# Setup
# ======================================================================

if not CODE_FOLDER:
    raise ValueError('Set CODE_FOLDER (in Settings) to the 03-micro_motifs/code folder of this repository')
sys.path.insert(0, CODE_FOLDER)
import motif_settings as S
import motif_data
import motif_utils
from motif_features import orbit_pooled_features_windowed

motif_utils.override_settings(globals())
motif_utils.require(globals(), ['TRACKS_FOLDER', 'RESULTS_FOLDER'])
os.makedirs(RESULTS_FOLDER, exist_ok=True)
W = S.WINDOW_FRAMES
print(S.summary())

# ======================================================================
# 1. Features of every window
# ======================================================================

track_files = motif_data.list_track_files(TRACKS_FOLDER)
if ONLY_SESSIONS:
    track_files = [f for f in track_files if any(k.strip() in f for k in ONLY_SESSIONS.split(','))]
print(f'{len(track_files)} track files')

data_list, used_files = [], []
for track_file in track_files:
    xy_coordinates = motif_data.read_tracks(track_file)

    # Only sessions where the animal is present long enough
    present = ~np.isnan(xy_coordinates[:, S.USED_POINTS[0], 0])
    if present.sum() < MIN_PRESENT_FRAMES:
        print(f'{track_file}: animal present in {present.sum()} frames, skipped')
        continue

    F = orbit_pooled_features_windowed(xy_coordinates, S.USED_POINTS, S.MIRROR_PAIRS, W)

    # Remove windows with any missing point
    nanrows = np.isnan(F).any(axis=-1)
    F = F[~nanrows]
    print(f'{track_file}: {len(F)} windows')

    data_list.append(F)
    used_files.append(track_file)

F = np.concatenate(data_list, axis=0)
del data_list
gc.collect()
print(f'{F.shape[0]} windows x {F.shape[1]} features')

# ======================================================================
# 2. Standardise and fit PCA
# ======================================================================

scaler = StandardScaler()
pca_full = PCA()

Fz = scaler.fit_transform(F)
del F
gc.collect()

z_full = pca_full.fit_transform(Fz)
del Fz
gc.collect()

motif_utils.save({'scaler': scaler, 'pca': pca_full},
                 os.path.join(RESULTS_FOLDER, f'scale_and_pca_transforms_{W}frame.pkl'))

# ======================================================================
# 3. Keep components up to VARIANCE_THRESHOLD
# ======================================================================
# As in the original: keep_pcs is the (0-based) position of the last component at which the
# cumulative variance is still <= VARIANCE_THRESHOLD, and the first keep_pcs components are kept, i.e. one
# fewer than the number below VARIANCE_THRESHOLD (ours: 22). The final models' centres have this many
# columns, which is how the labelling step knows how many to use.
cumvar = np.cumsum(pca_full.explained_variance_ratio_)
keep_pcs = int(np.where(cumvar <= VARIANCE_THRESHOLD)[0][-1])
Z = z_full[:, :keep_pcs]
del z_full
gc.collect()
print(f'{keep_pcs} components kept ({cumvar[keep_pcs - 1]:.3f} of the variance)')

np.save(os.path.join(RESULTS_FOLDER, f'pca_features_{W}frame.npy'), Z)
motif_utils.save_json(os.path.join(RESULTS_FOLDER, 'features_info.json'), {
    'tracks_folder': TRACKS_FOLDER, 'sessions': [os.path.relpath(f, TRACKS_FOLDER) for f in used_files],
    'windows': int(len(Z)), 'components_kept': keep_pcs, 'variance_kept': float(cumvar[keep_pcs - 1]),
    'window_frames': W, 'used_points': [S.KEYPOINT_NAMES[i] for i in S.USED_POINTS],
    'mirror_pairs': [[S.KEYPOINT_NAMES[a], S.KEYPOINT_NAMES[b]] for a, b in S.MIRROR_PAIRS],
    'min_present_frames': MIN_PRESENT_FRAMES, 'variance_threshold': VARIANCE_THRESHOLD})
print('Saved transforms and reduced features to', RESULTS_FOLDER)
