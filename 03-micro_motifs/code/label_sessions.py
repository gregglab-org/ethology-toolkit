# label_sessions.py -- step 4: a motif label for every window of every session.
#
# For each session: features (motif_features.py), standardise and reduce with the saved transforms,
# keep the components the models were fitted on, and give each window the label of the nearest centre,
# for every k in clustering_all_k.pkl. Windows with any missing point get -1.
# Input: corrected tracks; scale_and_pca_transforms_<W>frame.pkl and clustering_all_k.pkl in RESULTS_FOLDER.
# Output: one file per session (path from motif_data.label_path; ours <LABELS_FOLDER>/<experiment>/Trial t arena a.pkl),
#   a dict {k: int8 array}. Each array has n_frames - W + 1 labels: label i describes frames i ... i+W-1,
#   i.e. it belongs to frame i + (W-1)/2 of the tracks (ours, W = 3: label i <-> frame i + 1).
#
# Adapted from the labelling section of the lab's original pose_clustering.py; unchanged except that
# all sessions in TRACKS_FOLDER are labelled (the original listed three experiment folders by name).
#
# Run line by line / chunk by chunk (e.g. RStudio), or from the command line:
#     python label_sessions.py --TRACKS_FOLDER path/to/tracenet --RESULTS_FOLDER path/to/motifs

import os
import sys
import numpy as np

# ======================================================================
# Settings
# ======================================================================

TRACKS_FOLDER = ''            # corrected tracks from 01-tracenet (required)
RESULTS_FOLDER = ''           # folder with the transforms and models (required)
LABELS_FOLDER = ''            # where label files are written; '' = <RESULTS_FOLDER>/cluster_labels
ONLY_SESSIONS = ''            # comma-separated text that track file paths must contain; '' = all
OVERWRITE = False             # False: skip sessions that already have labels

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
LABELS_FOLDER = LABELS_FOLDER or os.path.join(RESULTS_FOLDER, 'cluster_labels')
W = S.WINDOW_FRAMES

transforms = motif_utils.load(os.path.join(RESULTS_FOLDER, f'scale_and_pca_transforms_{W}frame.pkl'))
all_models = motif_utils.load(os.path.join(RESULTS_FOLDER, 'clustering_all_k.pkl'))
kvals = list(all_models.keys())
pca_dims = all_models[kvals[0]].cluster_centers_.shape[-1]     # components the models were fitted on
if transforms['scaler'].n_features_in_ != len(S.USED_POINTS) * W * (len(S.USED_POINTS) * W - 1) // 2:
    raise ValueError('The saved transforms were fitted on a different number of features than '
                     'motif_settings.py now gives (points used or window length changed?)')
if max(kvals) > 127:
    raise ValueError('Labels are saved as int8 (as in the original): k must be at most 127')
print(f'k: {kvals}; {pca_dims} components')

# ======================================================================
# Label every session
# ======================================================================

track_files = motif_data.list_track_files(TRACKS_FOLDER)
if ONLY_SESSIONS:
    track_files = [f for f in track_files if any(k.strip() in f for k in ONLY_SESSIONS.split(','))]

for track_file in track_files:
    save_file = motif_data.label_path(track_file, LABELS_FOLDER)
    if os.path.exists(save_file) and not OVERWRITE:
        print(f'{track_file}: labels already exist, skipped')
        continue

    xy_coordinates = motif_data.read_tracks(track_file)
    F = orbit_pooled_features_windowed(xy_coordinates, S.USED_POINTS, S.MIRROR_PAIRS, W)

    # The transforms and k-means don't accept NaN: zero those windows, label them -1 afterwards
    was_nan = np.isnan(F).any(axis=-1)
    F[was_nan] = 0

    Z = transforms['scaler'].transform(F)
    Z = transforms['pca'].transform(Z)
    Z = Z[:, :pca_dims]

    labels_all_k = {}
    for k in kvals:
        labels = all_models[k].predict(Z)
        labels[was_nan] = -1
        labels_all_k[k] = labels.astype(np.int8)

    os.makedirs(os.path.dirname(save_file), exist_ok=True)
    motif_utils.save(labels_all_k, save_file)
    print(f'{track_file}: {len(F)} windows, {was_nan.sum()} unlabelled -> {save_file}')
