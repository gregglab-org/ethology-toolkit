# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)

"""
cluster_inference.py — Assign micro-motif cluster labels to every frame of every tracking file.

Loads the saved streaming PCA transforms and the fitted k-means model, then processes
each tracking file to produce a label array of the same length as the tracking data:

  - Interior frames: assigned a cluster label 0..K-1
  - Frames with NaN keypoints (within the window): assigned -1
  - Border frames (first/last h frames with no complete window): assigned -1

The label arrays are saved as int8 .pkl files, organized by experiment, mirroring
the tracking data folder structure.
"""

import numpy as np
import os
import sys
import gc

REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

# in interactive Rstudio session, you can define all these paths manually.
# Change REPO_ROOT to wherever your repo copy is located
# REPO_ROOT = 'C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar/'

sys.path.insert(0, os.path.join(REPO_ROOT, 'analysis/01-pointnet/code/new_pointnet_model'))
from mouse_data_utils import load, save, trial_arena_from_name

# Import feature extraction from our streaming_pca module
def orbit_pooled_features_windowed(coords, W=3):
    """
    Build reflection/rotation/translation/scale-invariant pose features for each *center* frame
    using all pairwise distances among the landmarks drawn from a temporal window.

    Parameters
    ----------
    coords : np.ndarray
        Array of shape (T, N=14, 2) with landmark (x, y) coordinates per frame.
        NaNs are allowed; any distance touching a NaN becomes NaN.
    W : int
        Odd number of frames to use per window (e.g., 3, 5, 7, 9). The feature for a center frame
        uses landmarks from frames [t-h, ..., t+h], where h = (W-1)//2.

    Returns
    -------
    features : np.ndarray, shape (T - W + 1, D)
    """
    T, N_full, _ = coords.shape
    assert N_full == 14, "Expected 14 keypoints per frame."
    assert W % 2 == 1 and W >= 1, "W must be an odd positive integer."

    N = 12  # exclude tail points

    (NOSE, HEAD_C, EAR_L, EAR_R, NECK,
     BODY_L, BODY_M, BODY_R, HIP_L, HIP_M, HIP_R,
     TAIL_BASE, TAIL_C, TAIL_TIP) = range(14)

    LR_types = np.array([[EAR_L, EAR_R],
                         [BODY_L, BODY_R],
                         [HIP_L, HIP_R]], dtype=int)
    L_types = LR_types[:, 0]
    R_types = LR_types[:, 1]
    MID_types = np.array([NOSE, HEAD_C, NECK, BODY_M, HIP_M, TAIL_BASE], dtype=int)

    h = (W - 1) // 2
    n_out = T - 2 * h

    time_windows = (np.arange(n_out)[:, None] + np.arange(W)[None, :])
    windowed = coords[:, :N][time_windows]      # (n_out, W, N, 2)

    WN = W * N
    window_points = windowed.reshape(n_out, WN, 2)

    diffs = window_points[:, :, None, :] - window_points[:, None, :, :]  # (n_out, WN, WN, 2)
    D_raw = np.linalg.norm(diffs, axis=-1)                               # (n_out, WN, WN)

    iu_upper = np.triu_indices(WN, k=1)
    scale = np.nanmean(D_raw[:, iu_upper[0], iu_upper[1]], axis=1)
    D = D_raw / scale[:, None, None]

    slice_base = (np.arange(W) * N)[:, None]
    L_flat  = (slice_base + L_types[None, :]).astype(int)
    R_flat  = (slice_base + R_types[None, :]).astype(int)
    MID_flat = (slice_base + MID_types[None, :]).astype(int)

    L_all   = L_flat.reshape(-1)
    R_all   = R_flat.reshape(-1)
    MID_all = MID_flat.reshape(-1)

    # --- Distances ---
    tri_rows, tri_cols = np.triu_indices(len(MID_all), k=1)
    D_mid_to_mid = D[:, MID_all[tri_rows], MID_all[tri_cols]]

    D_L_to_mid = D[:, L_all[:, None], MID_all[None, :]].reshape(n_out, -1)
    D_R_to_mid = D[:, R_all[:, None], MID_all[None, :]].reshape(n_out, -1)

    tri_rows, tri_cols = np.triu_indices(len(L_all), k=1)
    D_ips_ll = D[:, L_all[tri_rows], L_all[tri_cols]]
    D_ips_rr = D[:, R_all[tri_rows], R_all[tri_cols]]

    D_cross_lr = D[:, L_all[tri_rows], R_all[tri_cols]]
    D_cross_rl = D[:, R_all[tri_rows], L_all[tri_cols]]

    D_matching = D[:, L_all, R_all]

    # Symmetrize
    features_list = [
        D_mid_to_mid,
        D_L_to_mid + D_R_to_mid,
        np.abs(D_L_to_mid - D_R_to_mid),
        D_ips_ll + D_ips_rr,
        np.abs(D_ips_ll - D_ips_rr),
        D_cross_lr + D_cross_rl,
        np.abs(D_cross_lr - D_cross_rl),
        D_matching,
    ]

    return np.concatenate(features_list, axis=-1)

# ──────────────────────────────────────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────────────────────────────────────

WINDOW_SIZE = 9
K = 25

TRACKING_DATA_ROOT = os.path.join(REPO_ROOT, 'analysis/01-pointnet/data/raw/best_pointnet_tracking_results')
EXPERIMENTS = ['24hr_fast', '72hr_fast', 'refed']

RESULTS_FOLDER = os.path.join(
    REPO_ROOT,
    f'analysis/03-micro_motifs/results/local_only/pose_clustering_{WINDOW_SIZE}frames/'
)
TRANSFORMS_FILE = os.path.join(RESULTS_FOLDER, f'streaming_pca_transforms_{WINDOW_SIZE}frame.pkl')
MODEL_FILE = os.path.join(RESULTS_FOLDER, f'kmeans_k{K}_{WINDOW_SIZE}frames.pkl')
LABELS_FOLDER = os.path.join(RESULTS_FOLDER, 'cluster_labels')


# ──────────────────────────────────────────────────────────────────────────────
# Inference function
# ──────────────────────────────────────────────────────────────────────────────

def predict_labels(xy_coordinates, W, mean, std, W_pca, km):
    """
    Assign cluster labels to every frame of a tracking file.

    Parameters
    ----------
    xy_coordinates : np.ndarray, shape (T, 14, 2)
    W : int — window size
    mean, std : np.ndarray (d,) — scaler parameters
    W_pca : np.ndarray (d, keep) — PCA projection matrix
    km : sklearn KMeans model

    Returns
    -------
    labels : np.ndarray, shape (T,), dtype int8
        Cluster label for each frame. -1 for border frames and NaN frames.
    """
    T = xy_coordinates.shape[0]
    h = (W - 1) // 2

    # Initialize all labels to -1 (border frames stay -1)
    labels = np.full(T, -1, dtype=np.int8)

    # Compute features for interior frames
    F = orbit_pooled_features_windowed(xy_coordinates, W)  # (T - 2h, D)
    assert len(F) == T - 2 * h

    # Identify NaN rows (any NaN in the feature vector for that window)
    has_nan = np.isnan(F).any(axis=1)

    # Zero-fill NaN rows so transform and predict don't complain
    F[has_nan] = 0

    # Apply saved StandardScaler + PCA
    F_std = (F.astype(np.float64) - mean) / std
    Z = (F_std @ W_pca).astype(np.float32)

    # Predict cluster labels
    predicted = km.predict(Z)

    # Write into the labels array at the correct offset, then mask NaN frames back to -1
    labels[h : h + len(F)] = predicted.astype(np.int8)
    labels[h : h + len(F)][has_nan] = -1

    return labels


# ══════════════════════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════════════════════


# ── Step 1: Load transforms and model ─────────────────────────────────────────

print("Loading transforms...")
transforms = load(TRANSFORMS_FILE)
mean  = transforms['mean']
std   = transforms['std']
W_pca = transforms['W_pca']
keep  = transforms['keep']
print(f"  PCA: {W_pca.shape[0]} features → {keep} components")

print("Loading k-means model...")
model_data = load(MODEL_FILE)
km = model_data['model']
print(f"  k={km.n_clusters}, centroid shape={km.cluster_centers_.shape}")


# ── Step 2: Run inference on all tracking files ───────────────────────────────

for exp in EXPERIMENTS:

    tracking_folder = os.path.join(TRACKING_DATA_ROOT, exp)
    exp_labels_folder = os.path.join(LABELS_FOLDER, exp)
    os.makedirs(exp_labels_folder, exist_ok=True)

    tracking_files = sorted(os.listdir(tracking_folder))

    for fname in tracking_files:

        filepath = os.path.join(tracking_folder, fname)
        xy = load(filepath).astype(np.float32)
        T = len(xy)

        labels = predict_labels(xy, WINDOW_SIZE, mean, std, W_pca, km)

        assert len(labels) == T, f"Label length {len(labels)} != tracking length {T}"

        n_valid = (labels >= 0).sum()
        n_nan = (labels == -1).sum()

        # Save with same filename as the tracking file
        trial, arena = trial_arena_from_name(fname)
        save_name = f'trial {trial} arena {arena}.pkl'
        save_path = os.path.join(exp_labels_folder, save_name)
        save(labels, save_path)

        print(f"  {exp}/{fname}:  T={T:,}  valid={n_valid:,}  nan/border={n_nan:,}")

        del xy, labels
        gc.collect()

    print()

print("Inference complete.")
print(f"Labels saved to: {LABELS_FOLDER}")
