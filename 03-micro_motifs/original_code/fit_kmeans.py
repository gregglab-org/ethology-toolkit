# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)

"""
fit_kmeans.py — Fit a high-quality k-means model at the chosen k value.

Two-stage strategy for getting the best possible clustering:

  Stage 1 (coarse search): Many MiniBatchKMeans restarts with large batch size.
      MiniBatchKMeans is fast but converges to an approximate solution. Running
      many independent restarts (each with multiple internal k-means++ inits)
      explores the initialization landscape broadly. We keep the top candidates
      ranked by inertia.

  Stage 2 (refinement): Full KMeans initialized from Stage 1 centroids.
      Full KMeans converges to the exact local optimum for a given initialization.
      By seeding it with the best MiniBatchKMeans centroids, we avoid the slow
      random-initialization phase of full KMeans while still getting an exact
      converged solution. This is strictly better than either method alone.

Loads PCA-reduced features from streaming_pca.py output.
Saves the final model to the local_only results folder.
"""

import numpy as np
import os
import sys
import time
from sklearn.cluster import KMeans, MiniBatchKMeans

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
K = 25                           # chosen from cluster_stability.py ARI peak

# Stage 1: MiniBatchKMeans — broad search
N_RESTARTS = 64                  # independent restarts (outer loop)
N_INIT_PER_RESTART = 10          # k-means++ inits per restart (inner; sklearn default is 3)
BATCH_SIZE = 256000              # large batches = closer to full KMeans accuracy
MAX_ITER_MB = 300                # generous iteration cap for convergence
MAX_NO_IMPROVEMENT = 30          # early stopping patience
REASSIGNMENT_RATIO = 0.01       # helps recover dead clusters

# Stage 2: Full KMeans — refinement of top candidates
N_REFINE = 5                     # number of top MiniBatch solutions to refine
MAX_ITER_FULL = 500              # full KMeans iteration cap

# Paths
RESULTS_FOLDER = os.path.join(
    REPO_ROOT,
    f'analysis/03-micro_motifs/results/local_only/pose_clustering_{WINDOW_SIZE}frames/'
)

PCA_FILE = os.path.join(RESULTS_FOLDER, f'pca_transformed_pose_features_{WINDOW_SIZE}frames.pkl')
MODEL_FILE = os.path.join(RESULTS_FOLDER, f'kmeans_k{K}_{WINDOW_SIZE}frames.pkl')


# ══════════════════════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════════════════════


# ── Step 1: Load data ─────────────────────────────────────────────────────────

print(f"Loading PCA features from:\n  {PCA_FILE}")
Z = load(PCA_FILE)
n, n_pcs = Z.shape
print(f"  Shape: {Z.shape}  ({Z.nbytes / 1e6:.0f} MB)")
print(f"  Fitting k={K}")


# ── Step 2: Stage 1 — MiniBatchKMeans broad search ───────────────────────────
# Each restart is an independent MiniBatchKMeans fit with a different random seed.
# We collect all of them and rank by inertia (within-cluster sum of squared distances).

print(f"\nStage 1: {N_RESTARTS} MiniBatchKMeans restarts "
      f"(batch_size={BATCH_SIZE:,}, n_init={N_INIT_PER_RESTART})...")

stage1_results = []  # list of (inertia, model)
t0 = time.time()

for seed in range(N_RESTARTS):

    mbk = MiniBatchKMeans(
        n_clusters=K,
        init='k-means++',
        n_init=N_INIT_PER_RESTART,
        batch_size=BATCH_SIZE,
        max_iter=MAX_ITER_MB,
        max_no_improvement=MAX_NO_IMPROVEMENT,
        reassignment_ratio=REASSIGNMENT_RATIO,
        random_state=seed,
        verbose=0,
    )
    mbk.fit(Z)

    stage1_results.append((mbk.inertia_, mbk))

    elapsed = time.time() - t0
    rate = (seed + 1) / elapsed
    eta = (N_RESTARTS - seed - 1) / rate
    print(f"  restart {seed+1:3d}/{N_RESTARTS}  "
          f"inertia={mbk.inertia_:.2e}  "
          f"[{elapsed:.0f}s elapsed, ~{eta:.0f}s remaining]")

# Sort by inertia (ascending = best first)
stage1_results.sort(key=lambda x: x[0])

print(f"\nStage 1 complete in {time.time() - t0:.0f}s")
print(f"  Best inertia:  {stage1_results[0][0]:.6e}")
print(f"  Worst inertia: {stage1_results[-1][0]:.6e}")
print(f"  Spread (worst/best - 1): {stage1_results[-1][0] / stage1_results[0][0] - 1:.4%}")


# ── Step 3: Stage 2 — Full KMeans refinement ─────────────────────────────────
# Take the top N_REFINE candidates from Stage 1 and run full KMeans starting
# from their centroids. Full KMeans computes exact cluster assignments on every
# iteration (no minibatch approximation), so it converges to the true local
# optimum for each initialization.

print(f"\nStage 2: Refining top {N_REFINE} candidates with full KMeans "
      f"(max_iter={MAX_ITER_FULL})...")
print("  (This is slower per run — uses all data on every iteration)")

stage2_results = []  # list of (inertia, model, source_seed)
t1 = time.time()

for rank in range(N_REFINE):
    mb_inertia, mb_model = stage1_results[rank]
    init_centroids = mb_model.cluster_centers_

    km = KMeans(
        n_clusters=K,
        init=init_centroids,
        n_init=1,               # single run: we already have a good initialization
        max_iter=MAX_ITER_FULL,
        tol=1e-6,               # tight convergence tolerance
        algorithm='elkan',      # fastest for low-dimensional dense data
        random_state=0,         # deterministic given the init
        verbose=0,
    )
    km.fit(Z)

    improvement = (mb_inertia - km.inertia_) / mb_inertia
    stage2_results.append((km.inertia_, km, rank))

    elapsed = time.time() - t1
    print(f"  candidate {rank+1}/{N_REFINE}  "
          f"MB inertia={mb_inertia:.6e} → full inertia={km.inertia_:.6e}  "
          f"improvement={improvement:.4%}  "
          f"iters={km.n_iter_}  [{elapsed:.0f}s elapsed]")

# Pick the overall best
stage2_results.sort(key=lambda x: x[0])
best_inertia, best_model, best_source = stage2_results[0]

print(f"\nStage 2 complete in {time.time() - t1:.0f}s")
print(f"  Best model: candidate {best_source+1} → inertia={best_inertia:.6e}")


# ── Step 4: Diagnostics ──────────────────────────────────────────────────────

labels = best_model.predict(Z)
cluster_sizes = np.bincount(labels, minlength=K)

print(f"\nCluster size summary (k={K}):")
print(f"  Min:    {cluster_sizes.min():,}")
print(f"  Max:    {cluster_sizes.max():,}")
print(f"  Median: {int(np.median(cluster_sizes)):,}")
print(f"  Std:    {int(np.std(cluster_sizes)):,}")

empty = (cluster_sizes == 0).sum()
if empty > 0:
    print(f"  WARNING: {empty} empty clusters!")


# ── Step 5: Save ──────────────────────────────────────────────────────────────

model_data = {
    'model': best_model,
    # 'k': K,
    # 'inertia': best_inertia,
    # 'cluster_sizes': cluster_sizes,
    # 'window_size': WINDOW_SIZE,
    # 'n_frames': n,
    # 'n_pcs': n_pcs,
    'stage1_inertias': [inertia for inertia, _ in stage1_results],
    'stage2_inertias': [inertia for inertia, _, _ in stage2_results],
}

save(model_data, MODEL_FILE)
print(f"\nSaved model → {MODEL_FILE}")

print("\n" + "=" * 70)
print(f"DONE — best k={K} model saved (inertia={best_inertia:.6e})")
print("=" * 70)


# centroids = best_model.cluster_centers_
# subsamp = np.random.choice(len(Z), 100000, replace=False)
# plt.clf()
# plt.scatter(Z[subsamp, 0], Z[subsamp, 1], s=0.1, alpha=0.3, color='gray')
# plt.scatter(centroids[:, 0], centroids[:, 1], s=60, c='red', marker='x', linewidths=2, zorder=5)
# plt.gca().set_aspect('equal')
# plt.xlabel('PC1')
# plt.ylabel('PC2')
# plt.show()
