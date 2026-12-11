# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)

"""
cluster_stability.py — ARI-based cluster stability test for selecting optimal k.

Loads the PCA-reduced feature matrix produced by streaming_pca.py, then runs a
split-half stability test across a range of k values. For each k:
  1. Draw two disjoint training subsets and a shared probe set from the data.
  2. Fit k-means independently on each training subset.
  3. Align cluster labels via Hungarian matching on centroids.
  4. Compute ARI and AMI between the two labelings of the probe set.
  5. Repeat many times to get a distribution of stability scores.

Peaks in ARI(k) indicate values of k where the clustering is most reproducible.

Outputs:
  - ARI/AMI score dictionaries saved as .pkl in local_only results folder
  - Boxplot of ARI scores vs k
  - Mean ARI line plot with peak annotations
  - ARI distribution heatmap across k
"""

import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from scipy.optimize import linear_sum_assignment

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

# in interactive Rstudio session, you can define all these paths manually.
# Change REPO_ROOT to wherever your repo copy is located
# REPO_ROOT = 'C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar/'

sys.path.insert(0, os.path.join(REPO_ROOT, 'analysis/01-pointnet/code/new_pointnet_model'))
from mouse_data_utils import load, save


# ──────────────────────────────────────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────────────────────────────────────

WINDOW_SIZE = 9

# Stability test parameters
K_RANGE = np.arange(2, 51)       # range of k values to test
N_SUB = 96000                    # training subset size (each of two splits)
N_PROBE = 96000                  # shared probe set size
N_REPEATS = 64                   # number of split-half repeats per k
N_INIT = 16                      # k-means restarts per fit
RANDOM_SEED = 131

# Paths
RESULTS_FOLDER = os.path.join(
    REPO_ROOT,
    f'analysis/03-micro_motifs/results/local_only/pose_clustering_{WINDOW_SIZE}frames/'
)
FIGURES_FOLDER = os.path.join(REPO_ROOT, 'analysis/03-micro_motifs/figures/')
os.makedirs(FIGURES_FOLDER, exist_ok=True)

PCA_FILE = os.path.join(RESULTS_FOLDER, f'pca_transformed_pose_features_{WINDOW_SIZE}frames.pkl')
ARI_FILE = os.path.join(RESULTS_FOLDER, f'ARI_scores_{WINDOW_SIZE}frames.pkl')
AMI_FILE = os.path.join(RESULTS_FOLDER, f'AMI_scores_{WINDOW_SIZE}frames.pkl')


# ──────────────────────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────────────────────

def align_perm(Ca, Cb):
    """Permutation p such that Cb[p[i]] best matches Ca[i] by L2 (Hungarian algorithm)."""
    D = ((Ca[:, None, :] - Cb[None, :, :]) ** 2).sum(-1)
    r, c = linear_sum_assignment(D)
    p = np.empty_like(c)
    p[r] = c
    return p


def kmeans_fit_predict(Z_train, Z_probe, k, n_init, seed):
    """Fit k-means on Z_train, predict labels on Z_probe. Returns (centroids, labels)."""
    km = KMeans(
        n_clusters=k, init='k-means++', n_init=n_init,
        max_iter=500, tol=1e-4, algorithm='elkan',
        random_state=seed
    )
    km.fit(Z_train)
    labels_probe = km.predict(Z_probe)
    return km.cluster_centers_, labels_probe


def find_peaks(ari_scores):
    """
    Identify local peaks in mean ARI vs k, ranked by prominence
    (deviation above the local 5-point mean).
    """
    all_k = np.sort(list(ari_scores.keys()))
    ari_avg = np.array([np.mean(ari_scores[k]) for k in all_k])

    peaks = []
    for i in range(2, len(all_k) - 2):
        if ari_avg[i] > ari_avg[i - 1] and ari_avg[i] > ari_avg[i + 1]:
            local_mean = np.mean(ari_avg[i - 2 : i + 3])
            prominence = ari_avg[i] - local_mean
            peaks.append((all_k[i], prominence))

    # Sort by prominence (descending)
    peaks.sort(key=lambda x: x[1], reverse=True)
    return peaks


# ──────────────────────────────────────────────────────────────────────────────
# Plotting functions
# ──────────────────────────────────────────────────────────────────────────────

def plot_ari_boxplot(ari_scores, peaks=None, save_path=None):
    """Boxplot of ARI score distributions for each k, with optional peak markers."""
    all_k = np.sort(list(ari_scores.keys()))
    data = [ari_scores[k] for k in all_k]

    flierprops = dict(marker='o', markersize=1, markerfacecolor='black', linestyle='none')

    fig, ax = plt.subplots(figsize=(max(8, len(all_k) * 0.25), 5))
    bp = ax.boxplot(data, labels=all_k, flierprops=flierprops, widths=0.6)

    # Overlay mean line
    means = [np.mean(ari_scores[k]) for k in all_k]
    ax.plot(range(1, len(all_k) + 1), means, '-', color='#3C5488', lw=1.5, alpha=0.8, zorder=3)

    # Mark peaks
    if peaks is not None:
        for peak_k, prominence in peaks:
            if peak_k in all_k:
                idx = np.where(all_k == peak_k)[0][0] + 1  # boxplot uses 1-indexed positions
                ax.axvline(x=idx, color='red', linestyle='dotted', linewidth=1, alpha=0.6)
                ax.text(idx, ax.get_ylim()[1], f'k={peak_k}',
                        ha='center', va='bottom', fontsize=7, color='red', rotation=90)

    ax.set_xlabel('k (number of clusters)')
    ax.set_ylabel('Adjusted Rand Index')
    ax.set_title(f'Cluster stability (ARI) — W={WINDOW_SIZE}, {N_REPEATS} repeats')
    ax.tick_params(axis='x', labelsize=6, rotation=90)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_ari_mean_line(ari_scores, ami_scores=None, peaks=None, save_path=None):
    """Mean ARI (and optionally AMI) vs k, with peak annotations."""
    all_k = np.sort(list(ari_scores.keys()))
    ari_means = np.array([np.mean(ari_scores[k]) for k in all_k])
    ari_sems = np.array([np.std(ari_scores[k]) / np.sqrt(len(ari_scores[k])) for k in all_k])

    fig, ax = plt.subplots(figsize=(max(8, len(all_k) * 0.2), 4.5))

    ax.fill_between(all_k, ari_means - ari_sems, ari_means + ari_sems,
                     alpha=0.2, color='#3C5488')
    ax.plot(all_k, ari_means, 'o-', color='#3C5488', lw=1.5, ms=3, label='ARI (mean ± SEM)')

    if ami_scores is not None:
        ami_means = np.array([np.mean(ami_scores[k]) for k in all_k if k in ami_scores])
        ami_k = np.array([k for k in all_k if k in ami_scores])
        ax.plot(ami_k, ami_means, 's-', color='#E64B35', lw=1.2, ms=3, alpha=0.7, label='AMI (mean)')

    if peaks is not None:
        for peak_k, prominence in peaks:
            if peak_k in all_k:
                idx = np.where(all_k == peak_k)[0][0]
                ax.annotate(f'k={peak_k}', xy=(peak_k, ari_means[idx]),
                            xytext=(0, 12), textcoords='offset points',
                            ha='center', fontsize=7, color='red',
                            arrowprops=dict(arrowstyle='->', color='red', lw=0.8))

    ax.set_xlabel('k (number of clusters)')
    ax.set_ylabel('Score')
    ax.set_title(f'Cluster stability vs k — W={WINDOW_SIZE}')
    ax.legend(fontsize=9)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_ari_heatmap(ari_scores, save_path=None):
    """
    Heatmap of ARI score distributions across k.
    Each column is a histogram of ARI scores for one value of k,
    with sqrt-scaled color to reveal structure in the tails.
    """
    all_k = np.sort(list(ari_scores.keys()))
    n_bins = 50
    bin_range = (0.0, 1.0)

    img_cols = []
    for k in all_k:
        y = np.array(ari_scores[k])
        hist, _ = np.histogram(y, bins=n_bins, range=bin_range)
        hist = hist[::-1] / max(hist.sum(), 1)  # flip so high ARI is at top; normalize
        img_cols.append(hist)
    img = np.stack(img_cols, axis=1)

    fig, ax = plt.subplots(figsize=(max(8, len(all_k) * 0.25), 5))
    ax.imshow(np.sqrt(img), aspect='auto', cmap='inferno',
              extent=[all_k[0] - 0.5, all_k[-1] + 0.5, bin_range[0], bin_range[1]])

    ax.set_xlabel('k (number of clusters)')
    ax.set_ylabel('ARI score')
    ax.set_title(f'ARI distribution heatmap — W={WINDOW_SIZE}')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# RUN — Execute cells sequentially in an interactive session
# ══════════════════════════════════════════════════════════════════════════════


# ── Step 1: Load PCA-reduced features ────────────────────────────────────────

print(f"Loading PCA features from:\n  {PCA_FILE}")
Z = load(PCA_FILE)
n = len(Z)
print(f"  Shape: {Z.shape}  ({Z.nbytes / 1e6:.0f} MB)")
print(f"  Subsets require 2 × {N_SUB:,} + {N_PROBE:,} = {2*N_SUB + N_PROBE:,} frames")
print(f"  Available: {n:,} frames — {'OK' if n >= 2*N_SUB + N_PROBE else 'WARNING: not enough data!'}")


# ── Step 2: Load any previously saved scores (to allow resuming) ─────────────

ari_scores = {}
ami_scores = {}

if os.path.exists(ARI_FILE):
    ari_scores = load(ARI_FILE)
    ami_scores = load(AMI_FILE)
    print(f"Loaded existing scores for k = {sorted(ari_scores.keys())}")
else:
    print("No existing scores found — starting fresh.")


# ── Step 3: Run stability test ────────────────────────────────────────────────
# This is the expensive loop. It saves after each k, so you can interrupt and resume.


for k in K_RANGE:
    

    # Skip if we already have enough repeats for this k
    if k in ari_scores and len(ari_scores[k]) >= N_REPEATS:
        print(f"k={k:3d}  — already have {len(ari_scores[k])} repeats, skipping")
        continue

    # Resume partial runs
    ari_scores_k = ari_scores.get(k, [])
    ami_scores_k = ami_scores.get(k, [])
    n_remaining = N_REPEATS - len(ari_scores_k)


    for i in range(n_remaining):
      
        # for reproducibility even if we have to pause the loop and resume
        rep_idx = len(ari_scores_k)
        rng = np.random.default_rng(RANDOM_SEED * 100000 + k * 1000 + rep_idx)
        
        # Draw disjoint subsets: train_a, train_b, probe
        all_idx = np.arange(n)
        rng.shuffle(all_idx)
        Ia = all_idx[:N_SUB]
        Ib = all_idx[N_SUB : 2 * N_SUB]
        Ip = all_idx[2 * N_SUB : 2 * N_SUB + N_PROBE]

        Za, Zb, Zp = Z[Ia], Z[Ib], Z[Ip]

        # Fit two independent k-means models and predict on shared probe
        Ca, lab_a = kmeans_fit_predict(Za, Zp, k, N_INIT, seed=RANDOM_SEED + 1)
        Cb, lab_b = kmeans_fit_predict(Zb, Zp, k, N_INIT, seed=RANDOM_SEED + 2)

        # Align cluster labels from B to A
        perm = align_perm(Ca, Cb)
        lab_b = perm[lab_b]

        ari = adjusted_rand_score(lab_a, lab_b)
        ami = adjusted_mutual_info_score(lab_a, lab_b, average_method='arithmetic')

        ari_scores_k.append(ari)
        ami_scores_k.append(ami)

        print(f"k={k:3d}  rep={len(ari_scores_k):3d}/{N_REPEATS}  ARI={ari:.4f}  AMI={ami:.4f}")

    ari_scores[k] = ari_scores_k
    ami_scores[k] = ami_scores_k
    
    fig_boxplot = plot_ari_boxplot(
        ari_scores, peaks=None,save_path=None
    )

    # Save after each k so progress is not lost
    save(ari_scores, ARI_FILE)
    save(ami_scores, AMI_FILE)
    print(f"  → saved (k={k})")

print("\nStability test complete.")


# ── Step 4: Find peaks ───────────────────────────────────────────────────────

peaks = find_peaks(ari_scores)

print("\nPeaks (by prominence):")
for peak_k, prominence in peaks:
    mean_ari = np.mean(ari_scores[peak_k])
    print(f"  k={peak_k:3d}   mean ARI={mean_ari:.4f}   prominence={prominence:.4f}")


# ── Step 5: Figures ───────────────────────────────────────────────────────────

fig_boxplot = plot_ari_boxplot(
    ari_scores, peaks=peaks,
    save_path=os.path.join(FIGURES_FOLDER, f'cluster_stability_boxplot_{WINDOW_SIZE}frames.pdf')
)

fig_line = plot_ari_mean_line(
    ari_scores, ami_scores=ami_scores, peaks=peaks,
    save_path=os.path.join(FIGURES_FOLDER, f'cluster_stability_line_{WINDOW_SIZE}frames.pdf')
)

fig_heatmap = plot_ari_heatmap(
    ari_scores,
    save_path=os.path.join(FIGURES_FOLDER, f'cluster_stability_heatmap_{WINDOW_SIZE}frames.pdf')
)
