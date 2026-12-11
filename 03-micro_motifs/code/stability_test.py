# stability_test.py -- step 2: how reproducible k-means is for each number of motifs (k), to choose k.
#
# For each k in K_VALUES, N_REPEATS times: draw three separate random sets of windows (N_SUB, N_SUB,
# N_PROBE), fit k-means to the first two separately, label the third with both fits, and measure
# how well the two labellings agree (adjusted Rand index, ARI; also adjusted mutual information, AMI;
# 1 = identical, 0 = chance). Values of k where the mean ARI is higher than at both neighbouring k
# are candidate peaks, ranked by how far they rise above the mean of the 5 values around them
# (ours: k = 21 most prominent, scanning k = 2-75).
# Input: pca_features_<W>frame.npy from fit_features_pca.py.
# Output (in RESULTS_FOLDER):
#   stability_scores_<W>frame.pkl   {'ari': {k: [scores]}, 'ami': {k: [scores]}}; added to on each run,
#                                   so the k range can be covered in several runs; k already done are skipped
#   stability_<W>frame.png          mean ARI against k (all k scored so far), peaks marked
#
# Time: each k-means fit (N_SUB windows, 16 starts) took ~8 s at k = 21 on 2 CPU cores, so ~20 min per
# k with 64 repeats, and roughly a day for k = 2-75 (more for large k). Try a short run first
# (e.g. --K_VALUES 20,21 --N_REPEATS 2).
#
# Adapted from the stability section of ../original_code/pose_clustering.py (the code used for the paper);
# method and numbers unchanged. The random subsets come from SEED (the original was unseeded, so its
# scores vary slightly between runs; the peaks should not).
#
# Run line by line / chunk by chunk (e.g. RStudio), or from the command line:
#     python stability_test.py --RESULTS_FOLDER path/to/motifs --K_VALUES 2-75

import os
import sys
import numpy as np

# ======================================================================
# Settings
# ======================================================================

RESULTS_FOLDER = ''           # folder with the output of fit_features_pca.py; scores are written here (required)
K_VALUES = '2-75'             # numbers of clusters to test: e.g. '2-75' or '19,20,21' or '2-10,21'
N_SUB = 96000                 # windows in each of the two fitted sets
N_PROBE = 96000               # windows in the set the two fits are compared on
N_INIT = 16                   # k-means starts per fit (best kept)
N_REPEATS = 64                # repeats per k
SEED = 0                      # random seed for the subsets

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
from motif_clustering import stability_scores, find_peaks

motif_utils.override_settings(globals())
motif_utils.require(globals(), ['RESULTS_FOLDER'])
W = S.WINDOW_FRAMES


def parse_k_values(text):
    """'2-5,21' -> [2, 3, 4, 5, 21]"""
    ks = []
    for part in str(text).split(','):
        a, _, b = part.strip().partition('-')
        ks += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return ks


Z = np.load(os.path.join(RESULTS_FOLDER, f'pca_features_{W}frame.npy'))
print(f'{Z.shape[0]} windows x {Z.shape[1]} components')

scores_file = os.path.join(RESULTS_FOLDER, f'stability_scores_{W}frame.pkl')
scores = motif_utils.load(scores_file) if os.path.exists(scores_file) else {'ari': {}, 'ami': {}}

# ======================================================================
# Scores for each k
# ======================================================================

rng = np.random.default_rng(SEED)
for k in parse_k_values(K_VALUES):
    if k in scores['ari'] and len(scores['ari'][k]) >= N_REPEATS:
        print(f'k = {k}: already scored, skipped')
        continue
    ari, ami = stability_scores(Z, k, rng, n_sub=N_SUB, n_probe=N_PROBE, n_init=N_INIT, n_avg=N_REPEATS)
    scores['ari'][k] = ari
    scores['ami'][k] = ami
    motif_utils.save(scores, scores_file)            # saved after every k

# ======================================================================
# Peaks and plot
# ======================================================================

peaks = find_peaks(scores['ari'])
print('Peaks (k, prominence), most prominent first:')
for k, mag in peaks:
    print(f'  {k}\t{mag:.4f}')

from matplotlib.figure import Figure
all_k = np.sort(list(scores['ari'].keys()))
fig = Figure(figsize=(8, 4))
ax = fig.subplots()
ax.boxplot([scores['ari'][k] for k in all_k], positions=all_k, widths=0.6, showfliers=False)
ax.plot(all_k, [np.mean(scores['ari'][k]) for k in all_k], color='black', label='mean ARI')
for k, _ in peaks:
    ax.axvline(k, color='red', linestyle='dotted', linewidth=0.8)
ax.set_xlabel('number of clusters (k)')
ax.set_ylabel('ARI between two fits')
ax.set_title('Stability of k-means; dotted: peaks')
ax.tick_params(axis='x', labelsize=6)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS_FOLDER, f'stability_{W}frame.png'), dpi=150)
