"""
motif_features.py -- pose features for motifs: all pairwise distances among the keypoints of a
short window of frames, made independent of position, orientation, size and left/right handedness.

For each centre frame t, take the keypoints used (motif_settings.USED_POINTS) in frames
t-h ... t+h (W = 2h+1 frames) and compute every distance between two of these W x n points.
  - Distances don't change when the animal moves or turns.
  - Dividing by the window's mean distance removes size (and camera distance).
  - Handedness ("orbit pooling"): a mirror image swaps every left point with its right partner
    (motif_settings.MIRROR_PAIRS) in every frame; midline points stay put. Under that swap, each
    distance either stays the same (e.g. nose-to-neck, or left ear-to-right ear in the same frame)
    or trades places with exactly one partner distance (e.g. left ear-nose <-> right ear-nose).
    Unchanged distances are kept as they are; each partner pair is replaced by its SUM and the
    ABSOLUTE VALUE OF ITS DIFFERENCE. Both are unchanged by mirroring; the difference still
    records how asymmetric the pose is, just not which side. A left turn and a right turn give
    the same features.
The number of features equals the number of distances: (W n)(W n - 1)/2 (630 for our 12 points
and 3 frames).

Generalised from orbit_pooled_features_windowed() in the lab's original pose_clustering.py, which
had our 14-point skeleton written in (12 points used; ears, body sides and hips as mirror pairs).
The computation and the order of features are unchanged; for our skeleton the output is identical
(checked by check_motif_features.py, which also tests the invariances for any skeleton).
"""

import warnings
import numpy as np


def feature_groups(used_points, mirror_pairs):
    """
    Sort the points used into left points, their right partners, and midline points, as positions
    within used_points. Each mirror pair must have both points in used_points; no point may be in
    two pairs; all other points used are treated as midline (unchanged by mirroring).
    """
    used_points = list(used_points)
    pos = {p: i for i, p in enumerate(used_points)}
    paired = [p for pair in mirror_pairs for p in pair]
    if len(set(paired)) != len(paired):
        raise ValueError('A keypoint appears in more than one mirror pair')
    for a, b in mirror_pairs:
        if a == b:
            raise ValueError('A mirror pair must be two different keypoints')
        if (a in pos) != (b in pos):
            raise ValueError(f'Mirror pair ({a}, {b}): use both points or neither')
    L_types = np.array([pos[a] for a, b in mirror_pairs if a in pos], dtype=int)
    R_types = np.array([pos[b] for a, b in mirror_pairs if a in pos], dtype=int)
    MID_types = np.array([pos[p] for p in used_points if p not in paired], dtype=int)
    return L_types, R_types, MID_types


def orbit_pooled_features_windowed(coords, used_points, mirror_pairs, W=3):
    """
    coords:       (T, keypoints, 2) coordinates; NaN allowed (any distance touching a NaN is NaN)
    used_points:  indices of the keypoints to use (motif_settings.USED_POINTS)
    mirror_pairs: (left, right) keypoint index pairs (motif_settings.MIRROR_PAIRS)
    W:            odd number of frames per window
    Returns (T - W + 1, (W n)(W n - 1)/2) features; row i describes frames i ... i+W-1, i.e. centre
    frame i + (W-1)/2 ("valid" mode: the first and last (W-1)/2 frames get no features).
    """
    assert W % 2 == 1 and W >= 1, "window_size must be an odd positive integer."
    T = coords.shape[0]
    N = len(used_points)

    # Left points, right partners, midline points (positions within the points used)
    L_types, R_types, MID_types = feature_groups(used_points, mirror_pairs)

    # ----- Build sliding windows over time -----
    h = (W - 1) // 2
    n_out = T - 2 * h

    # Gather windows: (n_out, W, N, 2)
    # Windows are [0..W-1], [1..W], ..., [T-W..T-1]
    time_windows = (np.arange(n_out)[:, None] + np.arange(W)[None, :])  # (n_out, W)
    windowed = coords[:, used_points][time_windows]                     # (n_out, W, N, 2)

    # Flatten time-slices within each window so we treat all window landmarks uniformly
    # Shape: (n_out, W*N, 2)
    WN = W * N
    window_points = windowed.reshape(n_out, WN, 2)

    # ----- Pairwise distances per window (translation & rotation invariant) -----
    diffs = window_points[:, :, None, :] - window_points[:, None, :, :]  # (n_out, WN, WN, 2)
    D_raw = np.linalg.norm(diffs, axis=-1)                               # (n_out, WN, WN)

    # ----- Per-window scale for scale invariance (mean of all distances in the window) -----
    iu_upper = np.triu_indices(WN, k=1)
    with warnings.catch_warnings():                                    # windows with no points: scale NaN, no warning
        warnings.simplefilter('ignore', RuntimeWarning)
        scale = np.nanmean(D_raw[:, iu_upper[0], iu_upper[1]], axis=1) # (n_out,)
    D = D_raw / scale[:, None, None]                                   # (n_out, WN, WN)

    # ----- Build flattened indices for each time slice in the window -----
    # For time slice s in [0..W-1], the flat index base is s*N
    slice_base = (np.arange(W) * N)[:, None]               # (W, 1)

    # Flat indices for L, R, and MID landmarks across all time slices
    L_all = (slice_base + L_types[None, :]).astype(int).reshape(-1)
    R_all = (slice_base + R_types[None, :]).astype(int).reshape(-1)
    MID_all = (slice_base + MID_types[None, :]).astype(int).reshape(-1)

    # =========================================================================
    # Raw distances are separated into types, some that need to be symmetrized and some that don't.
    # To symmetrize, whenever we have two raw distances that are the same type, but opposite handed,
    # we compute the sum and absolute difference, which are both invariant to handedness
    # =========================================================================
    # Distances between midline points (unchanged by mirroring)
    tri_rows, tri_cols = np.triu_indices(len(MID_all), k=1)
    D_mid_to_mid = D[:, MID_all[tri_rows], MID_all[tri_cols]]

    # Distances from handed points to midline points (left one <-> its right partner)
    D_L_to_mid = D[:, L_all[:, None], MID_all[None, :]].reshape(n_out, -1)
    D_R_to_mid = D[:, R_all[:, None], MID_all[None, :]].reshape(n_out, -1)

    # Distances between handed points on the same side (left-left <-> right-right)
    tri_rows, tri_cols = np.triu_indices(len(L_all), k=1)
    D_ips_ll = D[:, L_all[tri_rows], L_all[tri_cols]]
    D_ips_rr = D[:, R_all[tri_rows], R_all[tri_cols]]

    # Distances between handed points on opposite sides (left a-right b <-> right a-left b).
    # The upper triangle leaves out each point with its own partner in the same frame (below)
    D_cross_lr = D[:, L_all[tri_rows], R_all[tri_cols]]
    D_cross_rl = D[:, R_all[tri_rows], L_all[tri_cols]]

    # Each point with its own partner in the same frame, e.g. left ear-right ear (unchanged by mirroring)
    D_matching = D[:, L_all, R_all]

    # Symmetrize handed features
    D_side_to_mid_sum = D_L_to_mid + D_R_to_mid
    D_side_to_mid_diff = np.abs(D_L_to_mid - D_R_to_mid)

    D_ips_sum = D_ips_ll + D_ips_rr
    D_ips_diff = np.abs(D_ips_ll - D_ips_rr)

    D_cross_sum = D_cross_lr + D_cross_rl
    D_cross_diff = np.abs(D_cross_lr - D_cross_rl)

    features_list = [
      D_mid_to_mid,
      D_side_to_mid_sum, D_side_to_mid_diff,
      D_ips_sum, D_ips_diff,
      D_cross_sum, D_cross_diff,
      D_matching
    ]

    return np.concatenate(features_list, axis=-1)

