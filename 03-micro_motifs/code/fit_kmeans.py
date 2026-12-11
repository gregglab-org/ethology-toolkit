# fit_kmeans.py -- step 3: the final motif model(s): mini-batch k-means on all windows.
#
# For each chosen k: N_RESTARTS fits (seeds 0, 1, ...), each with N_INIT k-means++ starts, batches of
# BATCH_SIZE windows; the fit with the lowest within-cluster sum of squares (inertia) is kept.
# Input: pca_features_<W>frame.npy (fit_features_pca.py); for K_VALUES = 'peaks', also
#        stability_scores_<W>frame.pkl (stability_test.py).
# Output: clustering_all_k.pkl in RESULTS_FOLDER, a dict {k: fitted MiniBatchKMeans}. Models for other
#         k already in the file are kept. (Ours: k = 21, the most prominent peak, is the one used in the paper.)
#
# Adapted from the final-fit section of the lab's original pose_clustering.py (which fitted every peak);
# method and numbers unchanged.
#
# Run line by line / chunk by chunk (e.g. RStudio), or from the command line:
#     python fit_kmeans.py --RESULTS_FOLDER path/to/motifs --K_VALUES 21

import os
import sys
import numpy as np

# ======================================================================
# Settings
# ======================================================================

RESULTS_FOLDER = ''           # folder with the output of the earlier steps; models are written here (required)
K_VALUES = 'peaks'            # 'peaks' = every peak found by stability_test.py, or e.g. '21' or '13,21'
N_RESTARTS = 32               # fits per k with different seeds (best kept)
N_INIT = 32                   # k-means++ starts within each fit
BATCH_SIZE = 128000           # windows per mini-batch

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
import motif_utils
from motif_clustering import find_peaks, fit_final_kmeans

motif_utils.override_settings(globals())
motif_utils.require(globals(), ['RESULTS_FOLDER'])
W = S.WINDOW_FRAMES

Z = np.load(os.path.join(RESULTS_FOLDER, f'pca_features_{W}frame.npy'))
print(f'{Z.shape[0]} windows x {Z.shape[1]} components')

if str(K_VALUES) == 'peaks':
    scores = motif_utils.load(os.path.join(RESULTS_FOLDER, f'stability_scores_{W}frame.pkl'))
    k_list = [int(k) for k, _ in find_peaks(scores['ari'])]
else:
    k_list = [int(k) for k in str(K_VALUES).split(',')]
print('k:', k_list)

models_file = os.path.join(RESULTS_FOLDER, 'clustering_all_k.pkl')
all_models = motif_utils.load(models_file) if os.path.exists(models_file) else {}

# ======================================================================
# Fit
# ======================================================================

for k in k_list:
    all_models[k] = fit_final_kmeans(Z, k, n_restarts=N_RESTARTS, n_init=N_INIT, batch_size=BATCH_SIZE)
    motif_utils.save(all_models, models_file)        # saved after every k
    print(f'k = {k}: kept inertia {all_models[k].inertia_:.6g}')
