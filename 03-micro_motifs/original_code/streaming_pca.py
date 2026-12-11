# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)

"""
streaming_pca.py — Memory-efficient feature extraction and exact PCA via streaming covariance.

Replaces the feature-extraction + PCA portion of pose_clustering.py with a two-pass streaming
approach that never materializes the full (7M × D) feature matrix.

Pass 1: Accumulate sufficient statistics (mean, std, covariance) one chunk at a time.
Pass 2: Project all data through the exact StandardScaler + PCA and save the reduced matrix.

Peak RAM ≈ 1–2 GB regardless of dataset size (vs. ~160 GB for the naive approach at W=9).
"""

import numpy as np
import pickle as pkl
import os
import sys
import gc

# this will define REPO_ROOT relative to wherever this script is running
# depends on all the data existing in the same file structure as our dropbox
REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

# in interactive Rstudio session, you can define all these paths manually.
# Change REPO_ROOT to wherever your repo copy is located
# REPO_ROOT = 'C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar/'

TRACKING_DATA_ROOT = os.path.join(REPO_ROOT, 'analysis/01-pointnet/data/raw/best_pointnet_tracking_results')

sys.path.insert(0, os.path.join(REPO_ROOT, 'analysis/01-pointnet/code/new_pointnet_model'))
from mouse_data_utils import load, save


# ──────────────────────────────────────────────────────────────────────────────
# Parameters
# ──────────────────────────────────────────────────────────────────────────────

WINDOW_SIZE = 9
CHUNK_SIZE = 3000        # output windows per chunk (keeps diffs tensor ≈ 280 MB at W=9)
VARIANCE_THRESHOLD = 0.95
MIN_VALID_FRAMES = 5000

SAVE_FOLDER = os.path.join(
    REPO_ROOT,
    f'analysis/03-micro_motifs/results/local_only/pose_clustering_{WINDOW_SIZE}frames/'
)
os.makedirs(SAVE_FOLDER, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# Feature extraction (unchanged from pose_clustering.py)
# ──────────────────────────────────────────────────────────────────────────────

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
# Chunked feature extraction for a single file
# ──────────────────────────────────────────────────────────────────────────────

def extract_features_chunked(xy_coordinates, W, chunk_size=3000):
    """
    Yield F_chunk arrays from a single tracking file, where each chunk
    contains only rows without NaNs. Processes `chunk_size` output windows at a time
    to keep the (batch, WN, WN, 2) diffs tensor small.

    Parameters
    ----------
    xy_coordinates : np.ndarray, shape (T, 14, 2)
    W : int — window size (odd)
    chunk_size : int — number of output windows per chunk

    Yields
    ------
    F_clean : np.ndarray, shape (n_valid, D) — feature rows with no NaNs
    """
    T = xy_coordinates.shape[0]
    h = (W - 1) // 2
    n_out = T - 2 * h

    if n_out <= 0:
        return

    for start in range(0, n_out, chunk_size):
        end = min(start + chunk_size, n_out)
        # We need frames [start .. end + W - 1] from the original coordinate array
        coords_slice = xy_coordinates[start : end + 2 * h]

        F_chunk = orbit_pooled_features_windowed(coords_slice, W)

        # Remove rows with any NaN
        nan_mask = np.isnan(F_chunk).any(axis=1)
        F_clean = F_chunk[~nan_mask]

        if len(F_clean) > 0:
            yield F_clean


# ──────────────────────────────────────────────────────────────────────────────
# Discover and load tracking files
# ──────────────────────────────────────────────────────────────────────────────

def discover_tracking_files(tracking_base_folder):
    """Return list of (full_path, exp_name, filename) for all tracking files."""
    files = []
    for exp in sorted(os.listdir(tracking_base_folder)):
        tracking_folder = os.path.join(tracking_base_folder, exp)
        if not os.path.isdir(tracking_folder):
            continue
        for f in sorted(os.listdir(tracking_folder)):
            full_path = os.path.join(tracking_folder, f)
            files.append((full_path, exp, f))
    return files


def load_tracking_file(filepath, min_valid=5000):
    """Load a tracking file; return (xy_coords, has_enough_data)."""
    xy = load(filepath).astype(np.float32)
    valid = ~np.isnan(xy[:, 0, 0])
    return xy, valid.sum() >= min_valid


# ──────────────────────────────────────────────────────────────────────────────
# Pass 1: Streaming sufficient statistics
# ──────────────────────────────────────────────────────────────────────────────

def pass1_accumulate_statistics(tracking_files, W, chunk_size, min_valid_frames):
    """
    Single pass over all data, accumulating sum_x, sum_x2, sum_xx, and n
    for exact computation of mean, std, and covariance matrix.

    Returns
    -------
    sum_x  : np.ndarray (d,)
    sum_x2 : np.ndarray (d,)
    sum_xx : np.ndarray (d, d)
    n      : int
    d      : int
    file_frame_counts : list of (label, n_valid)
    """
    sum_x  = None
    sum_x2 = None
    sum_xx = None
    n = 0
    d = None
    file_frame_counts = []

    for filepath, exp, fname in tracking_files:
        xy, has_data = load_tracking_file(filepath, min_valid_frames)
        if not has_data:
            print(f"  [skip] {exp}/{fname} — insufficient valid frames")
            continue

        file_n = 0
        for F_chunk in extract_features_chunked(xy, W, chunk_size):
            if d is None:
                d = F_chunk.shape[1]
                sum_x  = np.zeros(d, dtype=np.float64)
                sum_x2 = np.zeros(d, dtype=np.float64)
                sum_xx = np.zeros((d, d), dtype=np.float64)
                print(f"  Feature dimensionality: {d}")

            # Cast to float64 for accumulation precision
            F64 = F_chunk.astype(np.float64)

            sum_x  += F64.sum(axis=0)
            sum_x2 += (F64 ** 2).sum(axis=0)
            sum_xx += F64.T @ F64          # (d, d) — BLAS-accelerated
            n      += len(F64)
            file_n += len(F64)

        del xy
        gc.collect()

        if file_n > 0:
            file_frame_counts.append((f"{exp}/{fname}", file_n))
            print(f"  {exp}/{fname}: {file_n:,} valid frames  (cumulative n = {n:,})")

    return sum_x, sum_x2, sum_xx, n, d, file_frame_counts


# ──────────────────────────────────────────────────────────────────────────────
# Derive exact scaler + PCA from sufficient statistics
# ──────────────────────────────────────────────────────────────────────────────

def derive_scaler_and_pca(sum_x, sum_x2, sum_xx, n, variance_threshold=0.95):
    """
    From streaming sufficient statistics, compute the exact StandardScaler parameters
    and PCA eigenvectors/eigenvalues — equivalent to fitting sklearn on the full dataset.

    Returns
    -------
    mean       : np.ndarray (d,)
    std        : np.ndarray (d,)
    W_pca      : np.ndarray (d, keep)
    eigenvalues: np.ndarray (d,)
    keep       : int
    var_ratio  : np.ndarray (d,)
    """
    mean = sum_x / n
    std  = np.sqrt(sum_x2 / n - mean ** 2)

    # Guard against zero-std features
    std = np.maximum(std, 1e-10)

    # Covariance of raw features
    cov = sum_xx / n - np.outer(mean, mean)

    # Correlation matrix = covariance of standardized features
    corr = cov / np.outer(std, std)

    # Eigen-decomposition (symmetric → eigh for speed + numerical stability)
    eigenvalues, eigenvectors = np.linalg.eigh(corr)

    # eigh returns ascending order — flip to descending
    eigenvalues  = eigenvalues[::-1].copy()
    eigenvectors = eigenvectors[:, ::-1].copy()

    # Clamp tiny negative eigenvalues from numerical noise
    eigenvalues = np.maximum(eigenvalues, 0.0)

    var_ratio = eigenvalues / eigenvalues.sum()
    cumvar = np.cumsum(var_ratio)
    keep = int(np.searchsorted(cumvar, variance_threshold)) + 1

    W_pca = eigenvectors[:, :keep]  # (d, keep)

    print(f"\n  PCA: retaining {keep} components for {variance_threshold*100:.0f}% variance")
    print(f"  Top-5 explained variance ratios: {var_ratio[:5]}")
    print(f"  Cumulative variance at component {keep}: {cumvar[keep-1]:.4f}")

    return mean, std, W_pca, eigenvalues, keep, var_ratio


# ──────────────────────────────────────────────────────────────────────────────
# Pass 2: Project all data and concatenate
# ──────────────────────────────────────────────────────────────────────────────

def pass2_project_data(tracking_files, W, chunk_size, min_valid_frames, mean, std, W_pca):
    """
    Second pass: apply StandardScaler + PCA projection to every file, chunk by chunk.

    Returns
    -------
    Z : np.ndarray (N_total, keep) in float32
    file_boundaries : list of (label, start_idx, end_idx)
    """
    reduced_chunks = []
    file_boundaries = []
    total = 0

    for filepath, exp, fname in tracking_files:
        xy, has_data = load_tracking_file(filepath, min_valid_frames)
        if not has_data:
            continue

        file_start = total
        for F_chunk in extract_features_chunked(xy, W, chunk_size):
            F_std = (F_chunk.astype(np.float64) - mean) / std
            F_reduced = (F_std @ W_pca).astype(np.float32)
            reduced_chunks.append(F_reduced)
            total += len(F_reduced)

        del xy
        gc.collect()

        if total > file_start:
            file_boundaries.append((f"{exp}/{fname}", file_start, total))
            print(f"  {exp}/{fname}: projected {total - file_start:,} frames  (cumulative = {total:,})")

    Z = np.concatenate(reduced_chunks, axis=0)
    return Z, file_boundaries


# ──────────────────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────────────────

# def save(x, filename):
#     os.makedirs(os.path.dirname(filename), exist_ok=True)
#     with open(filename, 'wb') as f:
#         pkl.dump(x, f)
# 

# ══════════════════════════════════════════════════════════════════════════════
# RUN — Execute cells sequentially in an interactive session
# ══════════════════════════════════════════════════════════════════════════════


# ── Step 1: Discover tracking files ──────────────────────────────────────────

tracking_files = discover_tracking_files(TRACKING_DATA_ROOT)
print(f"Found {len(tracking_files)} tracking files")


# ── Step 2: Pass 1 — accumulate streaming statistics ─────────────────────────

print("\nPass 1: Accumulating streaming statistics...")
sum_x, sum_x2, sum_xx, n, d, file_frame_counts = pass1_accumulate_statistics(
    tracking_files, WINDOW_SIZE, CHUNK_SIZE, MIN_VALID_FRAMES
)
print(f"\nPass 1 complete: {n:,} total valid frames, {d} features")
print(f"sum_xx memory: {sum_xx.nbytes / 1e6:.1f} MB")


# ── Step 3: Derive exact scaler + PCA ────────────────────────────────────────

print("\nDeriving exact scaler + PCA from sufficient statistics...")
mean, std, W_pca, eigenvalues, keep, var_ratio = derive_scaler_and_pca(
    sum_x, sum_x2, sum_xx, n, VARIANCE_THRESHOLD
)


# ── Step 4: Save transforms ──────────────────────────────────────────────────

transforms = {
    'mean': mean,
    'std': std,
    'W_pca': W_pca,
    'eigenvalues': eigenvalues,
    'var_ratio': var_ratio,
    'keep': keep,
    'n_frames': n,
    'window_size': WINDOW_SIZE,
    'variance_threshold': VARIANCE_THRESHOLD,
}
trans_file = os.path.join(SAVE_FOLDER, f'streaming_pca_transforms_{WINDOW_SIZE}frame.pkl')
save(transforms, trans_file)
print(f"Saved transforms → {trans_file}")

# Free the large covariance matrix
del sum_xx, sum_x, sum_x2
gc.collect()


# ── Step 5: Pass 2 — project all data ────────────────────────────────────────

print(f"\nPass 2: Projecting all data to {keep} PCs...")
Z, file_boundaries = pass2_project_data(
    tracking_files, WINDOW_SIZE, CHUNK_SIZE, MIN_VALID_FRAMES,
    mean, std, W_pca
)
print(f"\nFinal reduced matrix: {Z.shape}  ({Z.nbytes / 1e6:.0f} MB)")


# ── Step 6: Save outputs ─────────────────────────────────────────────────────

data_file = os.path.join(SAVE_FOLDER, f'pca_transformed_pose_features_{WINDOW_SIZE}frames.pkl')
save(Z, data_file)
print(f"Saved reduced features → {data_file}")

boundaries_file = os.path.join(SAVE_FOLDER, f'file_boundaries_{WINDOW_SIZE}frames.pkl')
save(file_boundaries, boundaries_file)
print(f"Saved file boundaries → {boundaries_file}")


# ── Summary ───────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("DONE")
print(f"  Total frames:      {n:,}")
print(f"  Feature dim:       {d}")
print(f"  PCA components:    {keep} ({VARIANCE_THRESHOLD*100:.0f}% variance)")
print(f"  Reduced matrix:    {Z.shape}")
print(f"  Files processed:   {len(file_boundaries)}")
print("=" * 70)


# ══════════════════════════════════════════════════════════════════════════════
# VALIDATION — Run on a single file to verify equivalence with pose_clustering.py
#
# This block loads one tracking file, computes features + scaler + PCA using
# both the streaming method (above) and the original sklearn approach, then
# checks that they produce the same result up to numerical precision.
#
# Run this AFTER the full pipeline above has completed (it uses `mean`, `std`,
# `W_pca` from the streaming fit), OR independently on a small single-file test.
# ══════════════════════════════════════════════════════════════════════════════

if True:

    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    
    # --- Pick one file ---
    test_file_path, test_exp, test_fname = tracking_files[0]
    print(f"\nValidation file: {test_exp}/{test_fname}")
    
    xy_test = load(test_file_path).astype(np.float32)
    
    
    # --- Original approach (all-in-memory, sklearn) ---
    F_orig = orbit_pooled_features_windowed(xy_test, WINDOW_SIZE)
    nan_mask_orig = np.isnan(F_orig).any(axis=1)
    F_orig_clean = F_orig[~nan_mask_orig]
    
    scaler_orig = StandardScaler()
    pca_orig = PCA()
    
    Fz_orig = scaler_orig.fit_transform(F_orig_clean)
    z_full_orig = pca_orig.fit_transform(Fz_orig)
    
    cumvar_orig = np.cumsum(pca_orig.explained_variance_ratio_)
    keep_orig = np.where(cumvar_orig <= VARIANCE_THRESHOLD)[0][-1] + 1
    # NOTE: the original script uses `cumvar <= .95` which keeps the last component
    # where cumvar is still ≤ 0.95, then takes that index. Our streaming version uses
    # searchsorted(cumvar, 0.95) + 1 which keeps the first component where cumvar ≥ 0.95.
    # These can differ by 1 component. For this validation we compare using the same keep.
    
    Z_orig = z_full_orig[:, :keep_orig]
    
    
    # --- Streaming approach (single-file) ---
    d_test = F_orig_clean.shape[1]
    
    s_sum_x  = np.zeros(d_test, dtype=np.float64)
    s_sum_x2 = np.zeros(d_test, dtype=np.float64)
    s_sum_xx = np.zeros((d_test, d_test), dtype=np.float64)
    s_n = 0
    
    for F_chunk in extract_features_chunked(xy_test, WINDOW_SIZE, CHUNK_SIZE):
        F64 = F_chunk.astype(np.float64)
        s_sum_x  += F64.sum(axis=0)
        s_sum_x2 += (F64 ** 2).sum(axis=0)
        s_sum_xx += F64.T @ F64
        s_n      += len(F64)
        print('.', end='')
    
    s_mean = s_sum_x / s_n
    s_std  = np.sqrt(s_sum_x2 / s_n - s_mean ** 2)
    s_std  = np.maximum(s_std, 1e-10)
    
    s_cov  = s_sum_xx / s_n - np.outer(s_mean, s_mean)
    s_corr = s_cov / np.outer(s_std, s_std)
    
    s_eigenvalues, s_eigenvectors = np.linalg.eigh(s_corr)
    s_eigenvalues  = s_eigenvalues[::-1].copy()
    s_eigenvectors = s_eigenvectors[:, ::-1].copy()
    s_eigenvalues  = np.maximum(s_eigenvalues, 0.0)
    
    s_W_pca = s_eigenvectors[:, :keep_orig]
    
    # Project
    Z_stream_chunks = []
    for F_chunk in extract_features_chunked(xy_test, WINDOW_SIZE, CHUNK_SIZE):
        F_std = (F_chunk.astype(np.float64) - s_mean) / s_std
        Z_stream_chunks.append((F_std @ s_W_pca).astype(np.float32))
        print('.', end='')
    
    Z_stream = np.concatenate(Z_stream_chunks, axis=0)
    
    
    # --- Compare ---
    # PCA eigenvectors are unique up to sign flips per component.
    # Align signs before comparing.
    assert Z_orig.shape == Z_stream.shape, f"Shape mismatch: {Z_orig.shape} vs {Z_stream.shape}"
    
    signs = np.sign(np.sum(Z_orig * Z_stream, axis=0))
    signs[signs == 0] = 1
    Z_stream_aligned = Z_stream * signs
    
    # Frame count
    print(f"\n  Frames — sklearn: {len(Z_orig):,}  streaming: {len(Z_stream):,}")
    assert len(Z_orig) == len(Z_stream), "Frame count mismatch!"
    
    # Mean
    mean_err = np.max(np.abs(scaler_orig.mean_ - s_mean))
    print(f"  Max |mean difference|:  {mean_err:.2e}")
    
    # Std
    std_err = np.max(np.abs(scaler_orig.scale_ - s_std))
    print(f"  Max |std difference|:   {std_err:.2e}")
    
    # Explained variance ratios
    s_var_ratio = s_eigenvalues / s_eigenvalues.sum()
    ev_err = np.max(np.abs(pca_orig.explained_variance_ratio_[:keep_orig] - s_var_ratio[:keep_orig]))
    print(f"  Max |var_ratio diff| (top {keep_orig}): {ev_err:.2e}")
    
    # Projected values
    max_abs_err = np.max(np.abs(Z_orig.astype(np.float32) - Z_stream_aligned))
    mean_abs_err = np.mean(np.abs(Z_orig.astype(np.float32) - Z_stream_aligned))
    corr_per_pc = [np.corrcoef(Z_orig[:, i], Z_stream_aligned[:, i])[0, 1] for i in range(keep_orig)]
    
    print(f"  Max |Z_orig - Z_stream|: {max_abs_err:.2e}")
    print(f"  Mean |Z_orig - Z_stream|: {mean_abs_err:.2e}")
    print(f"  Per-PC correlations (first 5): {[f'{c:.8f}' for c in corr_per_pc[:5]]}")
    
    all_close = max_abs_err < 1e-3 and all(c > 0.9999 for c in corr_per_pc)
    print(f"\n  {'✓ PASS' if all_close else '✗ FAIL'} — streaming PCA matches sklearn")
    
    
    plt.clf()
    #plt.scatter(Z_orig[:,0], Z_orig[:,1], s=0.1)
    plt.scatter(Z_stream_aligned[:,0], Z_stream_aligned[:,1], s=0.1, color='orange')
    
    plt.gca().set_aspect('equal')
    plt.show()
