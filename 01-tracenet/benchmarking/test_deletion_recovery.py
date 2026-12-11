"""
Deletion recovery test — measure PointNet's ability to reconstruct keypoints
that are missing (mask = 0, filled with COM + noise).

Three deletion modes in one script:
  1. Uniform random deletion:  each keypoint deleted independently with prob p
  2. Half-plane deletion:      a random line through the pose deletes one side
  3. Temporal gap deletion:    ALL keypoints deleted for a contiguous block of frames
     - centered gaps (flanking context on both sides)
     - leading-edge gaps  (context only after the gap)
     - trailing-edge gaps (context only before the gap)

The std dev for COM + noise fill matches training exactly:
  std = median across good frames of sqrt(var_x + var_y)
  computed on the first 12 (non-tail) keypoints.

Figures:
  1. Recovery error vs fraction missing — all three spatial deletion modes pooled
  2. Temporal gap error vs gap length — centered, leading, trailing
  3. Within-gap error profile — error by frame position for a representative gap
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# ── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

# in interactive Rstudio session, you can define all these paths manually.
# Change REPO_ROOT to wherever your repo copy is located
# REPO_ROOT = 'C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar/'

POINTNET_CODE_ROOT = os.path.join(REPO_ROOT, 'analysis/01-pointnet/code/new_pointnet_model')
POINTNET_DATA_ROOT = os.path.join(REPO_ROOT, 'analysis/01-pointnet/data/raw/best_pointnet_tracking_results')
POINTNET_MODEL_PATH = os.path.join(REPO_ROOT, 'analysis/01-pointnet/models/pointnet_new_architecture_all_data.pt')
LANDMARK_LABELS_ROOT = os.path.join(REPO_ROOT, 'analysis/00-vision/data/raw/labeled_dataset/landmark_labels')
FIGURE_ROOT = os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures/deletion_recovery_test')

sys.path.insert(0, POINTNET_CODE_ROOT)
from pointnet_architecture import PointCorrectionNet
from mouse_data_utils import (
    load,
    trial_arena_from_name,
    read_DLC_label_csv,
    get_arena_circle
)


# ── Shared helpers (same as other test scripts) ───────────────────────────

def load_model(model_path, model_dim, max_frames, device='cuda'):
    """Load PointCorrectionNet with saved weights."""
    model = PointCorrectionNet(
        frame_emb_dim=model_dim,
        mlp_middle_dim=model_dim,
        mix_dim=model_dim,
        max_frames=max_frames
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded model with {n_params:,} parameters from {model_path}")
    return model


def load_data(data_path):
    """Load all trial tracking data into a dictionary keyed by (exp, trial, arena)."""
    loaded_data = {}

    experiment_folders = os.listdir(data_path)
    for exp in experiment_folders:

        exp_folder = os.path.join(data_path, exp)
        trials = os.listdir(exp_folder)

        trial_paths = [os.path.join(exp_folder, f) for f in trials]

        for trial_path in trial_paths:

            xy_coordinates = load(trial_path).astype(np.float32)

            trial, arena = trial_arena_from_name(trial_path)
            loaded_data[(exp, trial, arena)] = xy_coordinates

            print((exp, trial, arena))

    return loaded_data


def sample_scaled_data_clips(data_dict, arena_scales, nclips, nframes=24):
    """Sample random clips scaled to cm. Reject any clips with NaNs."""
    data_keys = list(data_dict.keys())

    clips_list = []
    while len(clips_list) < nclips:

        random_trial_idx = np.random.choice(len(data_keys))
        key = data_keys[random_trial_idx]

        xy_coordinates = data_dict[key]
        scale = arena_scales[key]

        start_t = np.random.choice(len(xy_coordinates) - nframes)
        stop_t = start_t + nframes

        xy = xy_coordinates[start_t:stop_t] * scale

        # Reject samples that have nans
        if np.isnan(xy).sum() == 0:
            clips_list += [xy]

    return clips_list


# ── Std dev and COM fill (matches training exactly) ──────────────────────

def compute_clip_std(xy):
    """
    Compute the 2D spread std dev for a clip, matching training.
    Uses only the first 12 (non-tail) keypoints.
    std = median across frames of sqrt(var_x + var_y).

    Parameters:
        xy: (nframes, 14, 2) clean coordinates (no NaNs expected)
    Returns:
        std: scalar float
    """
    core = xy[:, :12, :]  # (nframes, 12, 2)
    vx = np.var(core[..., 0], axis=1)  # per-frame variance of x across 12 keypoints
    vy = np.var(core[..., 1], axis=1)  # per-frame variance of y across 12 keypoints
    frame_std = np.sqrt(vx + vy)
    return np.median(frame_std)


def fill_missing_with_com_noise(xy, missing_mask, std):
    """
    Replace deleted keypoints with center-of-mass + Gaussian noise,
    exactly as in training.

    Parameters:
        xy:           (nframes, 14, 2) — will be modified in place
        missing_mask: (nframes, 14) boolean — True for keypoints to delete
        std:          scalar noise std from compute_clip_std

    Returns:
        xy_filled: (nframes, 14, 2) with missing points replaced
    """
    xy_filled = xy.copy()

    # Temporarily set missing to NaN so nanmean ignores them
    xy_filled[missing_mask] = np.nan
    com = np.nanmean(xy_filled, axis=1)  # (nframes, 2)

    # For frames where ALL points are missing, com will be NaN.
    # Interpolate from nearest valid frames (matching training's fill_nan_gaps).
    for d in range(2):
        c = com[:, d]
        nans = np.isnan(c)
        if nans.all():
            # Fallback: use the overall mean from the clean data
            com[:, d] = np.mean(xy[:, :, d])
        elif nans.any():
            # Simple linear interpolation for NaN gaps
            valid_idx = np.where(~nans)[0]
            c[nans] = np.interp(np.where(nans)[0], valid_idx, c[valid_idx])
            # Extend to edges if needed
            if nans[0]:
                c[:valid_idx[0]] = c[valid_idx[0]]
            if nans[-1]:
                c[valid_idx[-1]+1:] = c[valid_idx[-1]]
            com[:, d] = c

    noise = np.random.normal(0, std, xy.shape).astype(np.float32)
    xy_filled[missing_mask] = (com[:, None, :] + noise)[missing_mask]

    return xy_filled


# ── Model inference with mask ─────────────────────────────────────────────

def run_pointnet_with_mask(model, xy_input, missing_mask, device='cuda'):
    """
    Run PointNet on one clip with an explicit visibility mask.
    Missing points should already be filled with COM + noise.

    Parameters:
        xy_input:     (nframes, 14, 2) input coordinates (filled)
        missing_mask: (nframes, 14) boolean — True where keypoints are missing

    Returns:
        xy_out: (out_frames, 14, 2) final-layer output
    """
    xy_tensor = torch.tensor(xy_input, device=device, dtype=torch.float32).unsqueeze(0)
    nframes, npoints, _ = xy_input.shape

    # mask = 1.0 for visible, 0.0 for missing
    mask_np = (~missing_mask).astype(np.float32)
    mask_tensor = torch.tensor(mask_np, device=device, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        xy_out_list = model(xy_tensor, mask_tensor)

    return xy_out_list[-1][0].cpu().numpy()


def run_pointnet_averaged(model, xy_clean, missing_mask, std,
                          n_samples=24, device='cuda'):
    """
    Run PointNet n_samples times, each with an independent COM + noise fill
    for missing points, and average the outputs.

    This mirrors the inference pipeline's sliding-window averaging: because
    each frame receives multiple overlapping predictions (each conditioned on
    a different noise fill for occluded points), the average is more stable
    than any single sample.

    Parameters:
        model:        loaded PointCorrectionNet
        xy_clean:     (nframes, 14, 2) clean coordinates
        missing_mask: (nframes, 14) boolean — True where keypoints are missing
        std:          scalar noise std from compute_clip_std
        n_samples:    number of independent noise fills to average over
        device:       torch device string

    Returns:
        xy_out_avg: (out_frames, 14, 2) averaged final-layer output
    """
    accum = None

    for _ in range(n_samples):
        xy_filled = fill_missing_with_com_noise(xy_clean, missing_mask, std)
        xy_out = run_pointnet_with_mask(model, xy_filled, missing_mask, device=device)

        if accum is None:
            accum = xy_out.copy()
        else:
            accum += xy_out

    return accum / n_samples


# ── Displacement computation ──────────────────────────────────────────────

def compute_deletion_displacements(xy_clean, xy_out, missing_mask):
    """
    Compute per-keypoint per-frame displacement from clean reference,
    trimming to match the model's output length.

    Returns:
        output_disp:   (out_frames, 14) displacement in cm
        mask_trimmed:  (out_frames, 14) boolean — True for deleted keypoints
    """
    out_frames = xy_out.shape[0]
    total_frames = xy_clean.shape[0]
    trim = (total_frames - out_frames) // 2

    clean_trimmed = xy_clean[trim:trim + out_frames]
    mask_trimmed = missing_mask[trim:trim + out_frames]

    output_disp = np.linalg.norm(xy_out - clean_trimmed, axis=-1)

    return output_disp, mask_trimmed


# ── Deletion corruption functions ─────────────────────────────────────────

def uniform_random_deletion(xy_clean, delete_prob):
    """
    Delete each keypoint independently with probability delete_prob.

    Returns:
        missing_mask: (nframes, 14) boolean
        actual_frac:  fraction of (nframes × 14) keypoints deleted
    """
    missing_mask = np.random.uniform(size=xy_clean.shape[:2]) < delete_prob
    actual_frac = missing_mask.mean()
    return missing_mask, actual_frac


def halfplane_deletion(xy_clean, max_iters=10, allowed_deletions=0.8):
    """
    Draw a random line through a random keypoint position and delete all
    keypoints on one side, matching the training augmentation.

    Returns:
        missing_mask: (nframes, 14) boolean
        actual_frac:  fraction of all keypoints deleted
    """
    nframes, npoints, _ = xy_clean.shape

    # Flatten all keypoint positions to sample a pivot
    all_pts = xy_clean.reshape(-1, 2)

    for _ in range(max_iters):
        pt = all_pts[np.random.choice(len(all_pts))]
        theta = np.random.uniform(0, 2 * np.pi)
        line = np.array([np.cos(theta), np.sin(theta)])

        vec_from_pt = xy_clean - pt  # (nframes, 14, 2)
        dots = np.sum(line * vec_from_pt, axis=-1)  # (nframes, 14)
        below_line = dots < 0

        frac = below_line.mean()
        if frac <= allowed_deletions and frac > 0.01:
            return below_line, frac

    # If no good sample found, do a minimal deletion
    below_line = np.zeros((nframes, npoints), dtype=bool)
    return below_line, 0.0


def temporal_gap_deletion(xy_clean, gap_length, position='center'):
    """
    Delete ALL 14 keypoints for a contiguous block of frames.

    Parameters:
        xy_clean:    (nframes, 14, 2)
        gap_length:  number of frames to delete
        position:    'center', 'leading', or 'trailing'
                     - center: gap in the middle, context on both sides
                     - leading: gap at the start, context only after
                     - trailing: gap at the end, context only before

    Returns:
        missing_mask: (nframes, 14) boolean
        gap_slice:    (start, stop) indices of the gap
    """
    nframes, npoints, _ = xy_clean.shape
    gap_length = min(gap_length, nframes)

    if position == 'center':
        start = (nframes - gap_length) // 2
    elif position == 'leading':
        start = 0
    elif position == 'trailing':
        start = nframes - gap_length
    else:
        raise ValueError(f"Unknown position: {position}")

    stop = start + gap_length

    missing_mask = np.zeros((nframes, npoints), dtype=bool)
    missing_mask[start:stop, :] = True

    return missing_mask, (start, stop)


# ── Test runners ──────────────────────────────────────────────────────────

def run_uniform_deletion_test(model, data_dict, arena_scales,
                              delete_probs, n_clips_per_level=500,
                              n_samples=24, nframes=24, device='cuda'):
    """
    Sweep uniform random deletion probability. For each level, sample clips,
    delete keypoints, run model with averaged noise-fill inference, collect
    displacements.
    """
    all_output_disp = []
    all_is_deleted = []
    all_target_prob = []
    all_actual_frac = []
    all_part_idx = []

    for pi, prob in enumerate(delete_probs):
        print(f"  Uniform deletion p = {prob:.2f}  ({pi+1}/{len(delete_probs)})")

        clips = sample_scaled_data_clips(data_dict, arena_scales,
                                         nclips=n_clips_per_level, nframes=nframes)

        for xy_clean in clips:
            std = compute_clip_std(xy_clean)
            missing_mask, actual_frac = uniform_random_deletion(xy_clean, prob)

            xy_out = run_pointnet_averaged(model, xy_clean, missing_mask, std,
                                           n_samples=n_samples, device=device)

            output_disp, mask_trimmed = compute_deletion_displacements(
                xy_clean, xy_out, missing_mask
            )

            n_pts = output_disp.size
            all_output_disp.append(output_disp.ravel())
            all_is_deleted.append(mask_trimmed.ravel())
            all_target_prob.append(np.full(n_pts, prob))
            all_actual_frac.append(np.full(n_pts, actual_frac))
            part_idx = np.tile(np.arange(14), (output_disp.shape[0], 1))
            all_part_idx.append(part_idx.ravel())

    return {
        'delete_probs': delete_probs,
        'all_output_disp': np.concatenate(all_output_disp),
        'all_is_deleted': np.concatenate(all_is_deleted),
        'all_target_prob': np.concatenate(all_target_prob),
        'all_actual_frac': np.concatenate(all_actual_frac),
        'all_part_idx': np.concatenate(all_part_idx),
    }


def run_halfplane_deletion_test(model, data_dict, arena_scales,
                                n_clips=2000, n_samples=24,
                                nframes=24, device='cuda'):
    """
    Run many half-plane deletions and bin results by the actual fraction deleted.
    Each sample gets a random deletion line, so the fraction varies naturally.
    """
    all_output_disp = []
    all_is_deleted = []
    all_actual_frac = []
    all_part_idx = []

    print(f"  Half-plane deletion: {n_clips} clips")

    clips = sample_scaled_data_clips(data_dict, arena_scales,
                                     nclips=n_clips, nframes=nframes)

    for ci, xy_clean in enumerate(clips):
        if (ci + 1) % 500 == 0:
            print(f"    clip {ci+1}/{n_clips}")

        std = compute_clip_std(xy_clean)
        missing_mask, actual_frac = halfplane_deletion(xy_clean)

        if actual_frac < 0.01:
            continue  # skip failed samples

        xy_out = run_pointnet_averaged(model, xy_clean, missing_mask, std,
                                       n_samples=n_samples, device=device)

        output_disp, mask_trimmed = compute_deletion_displacements(
            xy_clean, xy_out, missing_mask
        )

        n_pts = output_disp.size
        all_output_disp.append(output_disp.ravel())
        all_is_deleted.append(mask_trimmed.ravel())
        all_actual_frac.append(np.full(n_pts, actual_frac))
        part_idx = np.tile(np.arange(14), (output_disp.shape[0], 1))
        all_part_idx.append(part_idx.ravel())

    return {
        'all_output_disp': np.concatenate(all_output_disp),
        'all_is_deleted': np.concatenate(all_is_deleted),
        'all_actual_frac': np.concatenate(all_actual_frac),
        'all_part_idx': np.concatenate(all_part_idx),
    }


def run_temporal_gap_test(model, data_dict, arena_scales,
                          gap_lengths, positions=('center', 'leading', 'trailing'),
                          n_clips_per_condition=500, n_samples=24,
                          nframes=24, device='cuda'):
    """
    Sweep gap length × position. For each, delete ALL keypoints in a contiguous
    block, run model with averaged noise-fill inference, and measure
    reconstruction quality.

    Returns per-clip records with frame-level detail for within-gap analysis.
    """
    records = []

    for gap_len in gap_lengths:
        for pos in positions:
            label = f"  Temporal gap = {gap_len} frames, position = {pos}"
            print(label)

            clips = sample_scaled_data_clips(data_dict, arena_scales,
                                             nclips=n_clips_per_condition, nframes=nframes)

            for xy_clean in clips:
                std = compute_clip_std(xy_clean)
                missing_mask, (gap_start, gap_stop) = temporal_gap_deletion(
                    xy_clean, gap_len, position=pos
                )

                xy_out = run_pointnet_averaged(model, xy_clean, missing_mask, std,
                                               n_samples=n_samples, device=device)

                output_disp, mask_trimmed = compute_deletion_displacements(
                    xy_clean, xy_out, missing_mask
                )

                out_frames = xy_out.shape[0]
                total_frames = xy_clean.shape[0]
                trim = (total_frames - out_frames) // 2

                # For each output frame, record whether it was in the gap
                # and its distance from the nearest non-gap frame
                for fi in range(out_frames):
                    original_frame = fi + trim
                    in_gap = missing_mask[original_frame, 0]  # all keypoints same

                    if in_gap:
                        # Distance to nearest flank (in frames)
                        dist_to_start = original_frame - gap_start  # frames into gap
                        dist_to_end = gap_stop - 1 - original_frame
                        dist_to_nearest_flank = min(
                            original_frame - gap_start,       # distance from gap start
                            gap_stop - 1 - original_frame     # distance from gap end
                        )
                        # Relative position within gap (0 = start, 1 = end)
                        if gap_len > 1:
                            rel_pos = (original_frame - gap_start) / (gap_len - 1)
                        else:
                            rel_pos = 0.5
                    else:
                        dist_to_nearest_flank = -1
                        rel_pos = -1

                    # Mean displacement across all 14 keypoints for this frame
                    # and separately for core (0:12) keypoints
                    frame_disp_all = output_disp[fi, :].mean()
                    frame_disp_core = output_disp[fi, :12].mean()

                    records.append({
                        'gap_length': gap_len,
                        'position': pos,
                        'in_gap': in_gap,
                        'frame_idx_in_gap': original_frame - gap_start if in_gap else -1,
                        'dist_to_nearest_flank': dist_to_nearest_flank,
                        'rel_pos_in_gap': rel_pos,
                        'disp_all': frame_disp_all,
                        'disp_core': frame_disp_core,
                        'frac_deleted': gap_len / nframes,
                    })

    return pd.DataFrame(records)



# ── Figure helpers ────────────────────────────────────────────────────────

def _binned_stats(y, selector, frac_values, bin_edges):
    """
    Bin data by a continuous fraction variable and compute median + IQR.
    Returns centers, medians, q25, q75 — arrays with NaN where data is sparse.
    """
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    medians, q25, q75 = [], [], []
    for i in range(len(bin_edges) - 1):
        sel = selector & (frac_values >= bin_edges[i]) & (frac_values < bin_edges[i+1])
        if sel.sum() > 50:
            medians.append(np.median(y[sel]))
            q25.append(np.percentile(y[sel], 25))
            q75.append(np.percentile(y[sel], 75))
        else:
            medians.append(np.nan)
            q25.append(np.nan)
            q75.append(np.nan)
    return centers, np.array(medians), np.array(q25), np.array(q75)


def _plot_del_vis_on_ax(ax, x_del, med_del, q25_del, q75_del,
                        x_vis, med_vis, q25_vis, q75_vis,
                        color_del='#E64B35', color_vis='#3C5488',
                        marker_del='o', marker_vis='s',
                        label_del='Deleted keypoints',
                        label_vis='Visible keypoints'):
    """Plot deleted and visible median +/- IQR on a single axes."""
    ok_del = ~np.isnan(med_del)
    ok_vis = ~np.isnan(med_vis)

    ax.fill_between(x_del[ok_del], q25_del[ok_del], q75_del[ok_del],
                    alpha=0.15, color=color_del)
    ax.plot(x_del[ok_del], med_del[ok_del], f'{marker_del}-', color=color_del,
            lw=2, ms=6, label=label_del)

    ax.fill_between(x_vis[ok_vis], q25_vis[ok_vis], q75_vis[ok_vis],
                    alpha=0.15, color=color_vis)
    ax.plot(x_vis[ok_vis], med_vis[ok_vis], f'{marker_vis}-', color=color_vis,
            lw=2, ms=5, label=label_vis)


# ── Curve computation for each method ────────────────────────────────────

def _compute_uniform_curves(uniform_results, part_filter=None):
    """Extract deleted/visible median +/- IQR curves from uniform results."""
    y = uniform_results['all_output_disp']
    deleted = uniform_results['all_is_deleted']
    probs = uniform_results['all_target_prob']
    mask = np.ones(len(y), dtype=bool)
    if part_filter is not None:
        mask &= np.isin(uniform_results['all_part_idx'], part_filter)

    prob_levels = uniform_results['delete_probs']
    med_del, q25_del, q75_del = [], [], []
    med_vis, q25_vis, q75_vis = [], [], []

    for p in prob_levels:
        for arr_m, arr_q25, arr_q75, sel_flag in [
            (med_del, q25_del, q75_del, True),
            (med_vis, q25_vis, q75_vis, False),
        ]:
            sel = mask & (probs == p) & (deleted == sel_flag)
            if sel.sum() > 0:
                arr_m.append(np.median(y[sel]))
                arr_q25.append(np.percentile(y[sel], 25))
                arr_q75.append(np.percentile(y[sel], 75))
            else:
                arr_m.append(np.nan)
                arr_q25.append(np.nan)
                arr_q75.append(np.nan)

    return (prob_levels,
            np.array(med_del), np.array(q25_del), np.array(q75_del),
            np.array(med_vis), np.array(q25_vis), np.array(q75_vis))


def _compute_halfplane_curves(halfplane_results, bin_edges, part_filter=None):
    """Bin half-plane results by actual fraction; compute deleted/visible curves."""
    y = halfplane_results['all_output_disp']
    deleted = halfplane_results['all_is_deleted']
    frac = halfplane_results['all_actual_frac']
    mask = np.ones(len(y), dtype=bool)
    if part_filter is not None:
        mask &= np.isin(halfplane_results['all_part_idx'], part_filter)

    c_del, m_del, q25_del, q75_del = _binned_stats(y, mask & deleted, frac, bin_edges)
    c_vis, m_vis, q25_vis, q75_vis = _binned_stats(y, mask & ~deleted, frac, bin_edges)

    return (np.array(c_del),
            m_del, q25_del, q75_del,
            m_vis, q25_vis, q75_vis)


def _compute_temporal_gap_curves(gap_df, position='center', nframes=24):
    """
    Summarize temporal gap results as fraction-deleted vs error,
    for both gap (deleted) and non-gap (visible) frames.
    """
    sub = gap_df[gap_df['position'] == position]

    gap_lengths = sorted(sub['gap_length'].unique())
    fracs = np.array([gl / nframes for gl in gap_lengths])

    med_del, q25_del, q75_del = [], [], []
    med_vis, q25_vis, q75_vis = [], [], []

    for gl in gap_lengths:
        gl_data = sub[sub['gap_length'] == gl]

        in_gap = gl_data[gl_data['in_gap']]
        out_gap = gl_data[~gl_data['in_gap']]

        if len(in_gap) > 0:
            med_del.append(in_gap['disp_core'].median())
            q25_del.append(in_gap['disp_core'].quantile(0.25))
            q75_del.append(in_gap['disp_core'].quantile(0.75))
        else:
            med_del.append(np.nan); q25_del.append(np.nan); q75_del.append(np.nan)

        if len(out_gap) > 0:
            med_vis.append(out_gap['disp_core'].median())
            q25_vis.append(out_gap['disp_core'].quantile(0.25))
            q75_vis.append(out_gap['disp_core'].quantile(0.75))
        else:
            med_vis.append(np.nan); q25_vis.append(np.nan); q75_vis.append(np.nan)

    return (fracs,
            np.array(med_del), np.array(q25_del), np.array(q75_del),
            np.array(med_vis), np.array(q25_vis), np.array(q75_vis))


# ── Individual method plots (Figures 1a-1c) ──────────────────────────────

def plot_uniform_deletion(uniform_results, part_filter=None, save_path=None):
    """Figure 1a: Uniform random deletion — error vs fraction deleted."""
    fig, ax = plt.subplots(figsize=(6, 5))

    x, m_d, q25_d, q75_d, m_v, q25_v, q75_v = _compute_uniform_curves(
        uniform_results, part_filter)

    _plot_del_vis_on_ax(ax, x, m_d, q25_d, q75_d, x, m_v, q25_v, q75_v)

    ax.set_xlabel('Fraction of keypoints deleted')
    ax.set_ylabel('Output displacement from clean (cm)')
    ax.set_title('Uniform random deletion')
    ax.legend(fontsize=9, loc='upper left')
    ax.set_xlim(-0.02, max(x) + 0.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_halfplane_deletion(halfplane_results, part_filter=None, save_path=None):
    """Figure 1b: Half-plane deletion — error vs fraction deleted (binned)."""
    fig, ax = plt.subplots(figsize=(6, 5))

    bin_edges = np.array([0.0, 0.075, 0.15, 0.25, 0.35, 0.5, 0.65, 0.85])
    x, m_d, q25_d, q75_d, m_v, q25_v, q75_v = _compute_halfplane_curves(
        halfplane_results, bin_edges, part_filter)

    _plot_del_vis_on_ax(ax, x, m_d, q25_d, q75_d, x, m_v, q25_v, q75_v)

    ax.set_xlabel('Fraction of keypoints deleted')
    ax.set_ylabel('Output displacement from clean (cm)')
    ax.set_title('Half-plane deletion')
    ax.legend(fontsize=9, loc='upper left')
    ax.set_xlim(-0.02, 0.85)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_temporal_gap_deletion(gap_df, part_filter=None, save_path=None):
    """Figure 1c: Temporal gap (centered) — error vs fraction of frames deleted."""
    fig, ax = plt.subplots(figsize=(6, 5))

    x, m_d, q25_d, q75_d, m_v, q25_v, q75_v = _compute_temporal_gap_curves(
        gap_df, position='center')

    _plot_del_vis_on_ax(ax, x, m_d, q25_d, q75_d, x, m_v, q25_v, q75_v)

    ax.set_xlabel('Fraction of frames deleted (all keypoints)')
    ax.set_ylabel('Output displacement from clean (cm)')
    ax.set_title('Temporal gap (centered)')
    ax.legend(fontsize=9, loc='upper left')
    ax.set_xlim(-0.02, max(x) + 0.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


# ── Combined overlay plot (Figure 1d) ────────────────────────────────────

def plot_combined_deletion(uniform_results, halfplane_results, gap_df,
                           part_filter=None, save_path=None):
    """
    All three deletion methods on one axes.
    Shows only DELETED keypoints (median +/- IQR) to avoid clutter.
    Each method gets its own color and marker.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    # Uniform random
    x_u, m_u, q25_u, q75_u, _, _, _ = _compute_uniform_curves(
        uniform_results, part_filter)
    ok = ~np.isnan(m_u)
    ax.fill_between(x_u[ok], q25_u[ok], q75_u[ok], alpha=0.12, color='#3C5488')
    ax.plot(x_u[ok], m_u[ok], 'o-', color='#3C5488', lw=2, ms=6,
            label='Uniform random')

    # Half-plane
    bin_edges = np.array([0.0, 0.075, 0.15, 0.25, 0.35, 0.5, 0.65, 0.85])
    x_h, m_h, q25_h, q75_h, _, _, _ = _compute_halfplane_curves(
        halfplane_results, bin_edges, part_filter)
    ok = ~np.isnan(m_h)
    ax.fill_between(x_h[ok], q25_h[ok], q75_h[ok], alpha=0.12, color='#E64B35')
    ax.plot(x_h[ok], m_h[ok], 's-', color='#E64B35', lw=2, ms=6,
            label='Half-plane')

    # Temporal gap (centered)
    x_t, m_t, q25_t, q75_t, _, _, _ = _compute_temporal_gap_curves(
        gap_df, position='center')
    ok = ~np.isnan(m_t)
    ax.fill_between(x_t[ok], q25_t[ok], q75_t[ok], alpha=0.12, color='#00A087')
    ax.plot(x_t[ok], m_t[ok], 'D-', color='#00A087', lw=2, ms=6,
            label='Temporal gap (centered)')

    ax.set_xlabel('Fraction deleted')
    ax.set_ylabel('Output displacement on deleted points (cm)')
    ax.set_title('Deletion recovery — all methods (deleted keypoints only)')
    ax.legend(fontsize=9, loc='upper left')
    ax.set_xlim(-0.02, 0.75)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


# ── Temporal gap specific plots ───────────────────────────────────────────

def plot_temporal_gap_vs_length(gap_df, save_path=None):
    """
    Temporal gap error vs gap length in frames,
    with separate lines for centered, leading, and trailing gaps.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    colors = {'center': '#3C5488', 'leading': '#E64B35', 'trailing': '#F39B7F'}
    markers = {'center': 'o', 'leading': 's', 'trailing': 'D'}
    labels = {'center': 'Centered (both flanks)',
              'leading': 'Leading (right flank only)',
              'trailing': 'Trailing (left flank only)'}

    for pos in ['center', 'leading', 'trailing']:
        sub = gap_df[(gap_df['position'] == pos) & gap_df['in_gap']]
        grouped = sub.groupby('gap_length')['disp_core']

        gap_lens = sorted(sub['gap_length'].unique())
        medians = [grouped.get_group(g).median() for g in gap_lens]
        q25 = [grouped.get_group(g).quantile(0.25) for g in gap_lens]
        q75 = [grouped.get_group(g).quantile(0.75) for g in gap_lens]

        gap_lens = np.array(gap_lens)
        medians = np.array(medians)
        q25 = np.array(q25)
        q75 = np.array(q75)

        ax.fill_between(gap_lens, q25, q75, alpha=0.12, color=colors[pos])
        ax.plot(gap_lens, medians, f'{markers[pos]}-', color=colors[pos],
                lw=2, ms=6, label=labels[pos])

    ax.set_xlabel('Gap length (frames)')
    ax.set_ylabel('Reconstruction error on gap frames (cm)')
    ax.set_title('Temporal gap interpolation: error vs gap length')

    # Secondary x-axis in milliseconds (40 ms/frame)
    ax2 = ax.twiny()
    ax2.set_xlim(np.array(ax.get_xlim()) * 40)
    ax2.set_xlabel('Gap duration (ms)')

    ax.legend(fontsize=9, loc='upper left')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_within_gap_profile(gap_df, target_gap_length=8, save_path=None):
    """
    Error by frame position within the gap for a single gap length.
    Centered gaps should show a U-shape (edges better than center).
    Leading/trailing gaps show a ramp (far from context = worse).
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)

    positions = ['center', 'leading', 'trailing']
    titles = ['Centered (both flanks)',
              'Leading (right flank only)',
              'Trailing (left flank only)']
    colors = ['#3C5488', '#E64B35', '#F39B7F']

    for ax, pos, title, color in zip(axes, positions, titles, colors):
        sub = gap_df[(gap_df['position'] == pos) &
                     (gap_df['gap_length'] == target_gap_length) &
                     gap_df['in_gap']]

        if len(sub) == 0:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha='center')
            ax.set_title(title)
            continue

        grouped = sub.groupby('frame_idx_in_gap')['disp_core']
        frame_idxs = sorted(sub['frame_idx_in_gap'].unique())
        medians = [grouped.get_group(f).median() for f in frame_idxs]
        q25 = [grouped.get_group(f).quantile(0.25) for f in frame_idxs]
        q75 = [grouped.get_group(f).quantile(0.75) for f in frame_idxs]

        frame_idxs = np.array(frame_idxs)
        medians = np.array(medians)
        q25 = np.array(q25)
        q75 = np.array(q75)

        ax.fill_between(frame_idxs, q25, q75, alpha=0.2, color=color)
        ax.plot(frame_idxs, medians, 'o-', color=color, lw=2, ms=5)

        ax.set_xlabel('Frame position within gap')
        ax.set_title(title, fontweight='bold')

        # Mark the edges of the gap
        ax.axvline(0, ls=':', color='gray', alpha=0.5, lw=1)
        ax.axvline(target_gap_length - 1, ls=':', color='gray', alpha=0.5, lw=1)

    axes[0].set_ylabel('Reconstruction error (cm)')
    fig.suptitle(f'Within-gap error profile (gap = {target_gap_length} frames = {target_gap_length * 40} ms)',
                 fontweight='bold', y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_per_bodypart_recovery(uniform_results, target_prob=0.3, save_path=None):
    """
    Supplementary: per-body-part reconstruction error when that part is deleted.
    Shows which anatomical landmarks are most/least constrained by body geometry.
    """
    PART_NAMES = [
        'nose', 'head_center', 'ear_left', 'ear_right', 'neck',
        'body_left', 'body_center', 'body_right',
        'hip_left', 'hip_center', 'hip_right',
        'tail_base', 'tail_center', 'tail_tip'
    ]

    y = uniform_results['all_output_disp']
    deleted = uniform_results['all_is_deleted']
    probs = uniform_results['all_target_prob']
    parts = uniform_results['all_part_idx']

    sel_prob = probs == target_prob

    medians = []
    q25s = []
    q75s = []

    for pi in range(14):
        sel = sel_prob & deleted & (parts == pi)
        if sel.sum() > 10:
            medians.append(np.median(y[sel]))
            q25s.append(np.percentile(y[sel], 25))
            q75s.append(np.percentile(y[sel], 75))
        else:
            medians.append(np.nan)
            q25s.append(np.nan)
            q75s.append(np.nan)

    medians = np.array(medians)
    q25s = np.array(q25s)
    q75s = np.array(q75s)

    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(14)
    # Color by body region
    region_colors = ['#4DBBD5'] * 5 + ['#00A087'] * 3 + ['#3C5488'] * 3 + ['#F39B7F'] * 3
    ax.bar(x, medians, yerr=[medians - q25s, q75s - medians],
           color=region_colors, edgecolor='black', linewidth=0.5,
           capsize=3, error_kw={'lw': 1})

    ax.set_xticks(x)
    ax.set_xticklabels(PART_NAMES, rotation=45, ha='right')
    ax.set_ylabel('Reconstruction error when deleted (cm)')
    ax.set_title(f'Per-body-part recovery quality (p = {target_prob})')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_per_bodypart_recovery_all_fracs(uniform_results, delete_probs, save_path=None):
    """
    Per-body-part recovery across ALL deletion fractions in one panel.
    Bars for higher deletion rates are plotted behind lower ones (wider, 
    lighter), so the lowest-error bars (low p) sit in front.
    IQR shown as thin error bars on the frontmost (lowest p) bars only,
    to avoid visual clutter.
    """
    PART_NAMES = [
        'nose', 'head_ctr', 'ear_L', 'ear_R', 'neck',
        'body_L', 'body_ctr', 'body_R',
        'hip_L', 'hip_ctr', 'hip_R',
        'tail_base', 'tail_ctr', 'tail_tip'
    ]

    y = uniform_results['all_output_disp']
    deleted = uniform_results['all_is_deleted']
    probs = uniform_results['all_target_prob']
    parts = uniform_results['all_part_idx']

    # Sort fractions high-to-low so we draw the tallest bars first (behind)
    sorted_probs = np.sort(delete_probs)[::-1]
    n_probs = len(sorted_probs)

    # Colormap: light (high p, background) → saturated (low p, foreground)
    cmap = plt.cm.YlOrRd
    colors = [cmap(0.25 + 0.65 * i / (n_probs - 1)) for i in range(n_probs)]

    # Bar widths taper: widest in back, narrowest in front
    max_width = 0.85
    min_width = 0.35
    widths = np.linspace(max_width, min_width, n_probs)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(14)

    for pi, prob in enumerate(sorted_probs):
        medians = []
        q25s = []
        q75s = []
        for part_i in range(14):
            sel = (probs == prob) & deleted & (parts == part_i)
            if sel.sum() > 10:
                medians.append(np.median(y[sel]))
                q25s.append(np.percentile(y[sel], 25))
                q75s.append(np.percentile(y[sel], 75))
            else:
                medians.append(np.nan)
                q25s.append(np.nan)
                q75s.append(np.nan)

        medians = np.array(medians)
        q25s = np.array(q25s)
        q75s = np.array(q75s)

        # Error bars only on the frontmost (lowest p) layer
        is_front = (pi == n_probs - 1)
        if is_front:
            ax.bar(x, medians, width=widths[pi], color=colors[pi],
                   edgecolor='black', linewidth=0.5,
                   yerr=[medians - q25s, q75s - medians],
                   capsize=2, error_kw={'lw': 0.8, 'color': '0.3'},
                   label=f'p = {prob:.0%}', zorder=3 + pi)
        else:
            ax.bar(x, medians, width=widths[pi], color=colors[pi],
                   edgecolor='black', linewidth=0.3, alpha=0.9,
                   label=f'p = {prob:.0%}', zorder=3 + pi)

    ax.set_xticks(x)
    ax.set_xticklabels(PART_NAMES, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Reconstruction error when deleted (cm)')
    ax.set_title('Per-body-part recovery across deletion fractions')

    # Reverse legend order so lowest p is on top (matches visual foreground)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], fontsize=7.5, ncol=2,
              loc='upper right', title='Deletion prob', title_fontsize=8)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig




# ── Load model and data ──────────────────────────────────────────────────
data_dict = load_data(POINTNET_DATA_ROOT)

MODEL_DIM = 768
MAX_FRAMES = 32
model = load_model(POINTNET_MODEL_PATH, MODEL_DIM, MAX_FRAMES)

# Arena scale factors for converting to cm
landmark_labels = {}
experiment_folders = ['24hr_fast', '72hr_fast', 'refed']
for exp in experiment_folders:
    landmark_folder = os.path.join(LANDMARK_LABELS_ROOT, exp)
    csv_file = [file for file in os.listdir(landmark_folder) if '.csv' in file][0]
    csv_file = os.path.join(landmark_folder, csv_file)

    xcoords, ycoords, arena_names = read_DLC_label_csv(csv_file)

    trial_arena = [trial_arena_from_name(name) for name in arena_names]

    for i, (trial, arena) in enumerate(trial_arena):

        landmark_labels[(exp, trial, arena)] = pd.concat([
          xcoords.iloc[i],
          ycoords.iloc[i]
        ], axis=1).T

arena_scales = {}
for key, landmarks in landmark_labels.items():
    # The arena has a circular area with a radius of 17.5 centimeters
    center, radius = get_arena_circle(landmarks)
    arena_scales[key] = 17.5 / radius


# ── Run tests ─────────────────────────────────────────────────────────────

os.makedirs(FIGURE_ROOT, exist_ok=True)

# Number of independent noise-fill samples to average per clip.
# Mirrors the sliding-window overlap averaging in the inference pipeline.
N_SAMPLES = 24

# 1. Uniform random deletion
DELETE_PROBS = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])

print("\n== Uniform Random Deletion Test ==")
uniform_results = run_uniform_deletion_test(
    model, data_dict, arena_scales,
    delete_probs=DELETE_PROBS,
    n_clips_per_level=2000, n_samples=N_SAMPLES, nframes=24
)

# 2. Half-plane deletion
print("\n== Half-Plane Deletion Test ==")
halfplane_results = run_halfplane_deletion_test(
    model, data_dict, arena_scales,
    n_clips=2000, n_samples=N_SAMPLES, nframes=24
)

# 3. Temporal gap deletion
GAP_LENGTHS = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16]

print("\n== Temporal Gap Deletion Test ==")
gap_results = run_temporal_gap_test(
    model, data_dict, arena_scales,
    gap_lengths=GAP_LENGTHS,
    positions=('center', 'leading', 'trailing'),
    n_clips_per_condition=2000, n_samples=N_SAMPLES, nframes=24
)


# ── Generate figures ──────────────────────────────────────────────────────
matplotlib.rcParams['pdf.fonttype'] = 42

# Core body parts only (exclude tail) for main statistics
part_indices = list(range(12))

# Figure 1a: Uniform random deletion
fig1a = plot_uniform_deletion(
    uniform_results,
    part_filter=part_indices,
    save_path=os.path.join(FIGURE_ROOT, 'uniform_deletion_vs_fraction.pdf')
)

# Figure 1b: Half-plane deletion
fig1b = plot_halfplane_deletion(
    halfplane_results,
    part_filter=part_indices,
    save_path=os.path.join(FIGURE_ROOT, 'halfplane_deletion_vs_fraction.pdf')
)

# Figure 1c: Temporal gap (centered) as fraction
fig1c = plot_temporal_gap_deletion(
    gap_results,
    part_filter=part_indices,
    save_path=os.path.join(FIGURE_ROOT, 'temporal_gap_deletion_vs_fraction.pdf')
)

# Figure 1d: Combined overlay (deleted keypoints only)
fig1d = plot_combined_deletion(
    uniform_results, halfplane_results, gap_results,
    part_filter=part_indices,
    save_path=os.path.join(FIGURE_ROOT, 'combined_deletion_recovery.pdf')
)

# Figure 2: Temporal gap error vs gap length (frames) — centered/leading/trailing
fig2 = plot_temporal_gap_vs_length(
    gap_results,
    save_path=os.path.join(FIGURE_ROOT, 'temporal_gap_vs_length.pdf')
)

# Figure 3: Within-gap error profile (gap = 8 frames = 320 ms)
fig3 = plot_within_gap_profile(
    gap_results, target_gap_length=8,
    save_path=os.path.join(FIGURE_ROOT, 'within_gap_profile_8frames.pdf')
)

# # Figure 4 (supplementary): Per-body-part recovery
# fig4 = plot_per_bodypart_recovery(
#     uniform_results, target_prob=0.3,
#     save_path=os.path.join(FIGURE_ROOT, 'per_bodypart_recovery_p03.pdf')
# )

fig5 = plot_per_bodypart_recovery_all_fracs(
    uniform_results, DELETE_PROBS,
    save_path=os.path.join(FIGURE_ROOT, 'per_bodypart_recovery_all_fracs.pdf')
)
# ── Print summary statistics ─────────────────────────────────────────────

print(f"\n== Summary Statistics (n_samples={N_SAMPLES}) ==\n")

print("--- Uniform Random Deletion (core keypoints) ---")
for p in DELETE_PROBS:
    mask = (uniform_results['all_target_prob'] == p) & \
           np.isin(uniform_results['all_part_idx'], part_indices)
    del_mask = mask & uniform_results['all_is_deleted']
    vis_mask = mask & ~uniform_results['all_is_deleted']

    y = uniform_results['all_output_disp']
    del_med = np.median(y[del_mask]) if del_mask.sum() > 0 else np.nan
    vis_med = np.median(y[vis_mask]) if vis_mask.sum() > 0 else np.nan
    print(f"  p={p:.2f}:  deleted median = {del_med:.4f} cm,  "
          f"visible median = {vis_med:.4f} cm")

print("\n--- Temporal Gap (centered, core keypoints) ---")
gap_centered = gap_results[
    (gap_results['position'] == 'center') & gap_results['in_gap']
]
for gl in GAP_LENGTHS:
    sub = gap_centered[gap_centered['gap_length'] == gl]
    if len(sub) > 0:
        print(f"  gap={gl:2d} frames ({gl*40:4d} ms):  "
              f"median error = {sub['disp_core'].median():.4f} cm,  "
              f"IQR = [{sub['disp_core'].quantile(0.25):.4f}, "
              f"{sub['disp_core'].quantile(0.75):.4f}]")

print("\n--- Temporal Gap: Centered vs One-Sided ---")
for gl in [4, 8, 12]:
    for pos in ['center', 'leading', 'trailing']:
        sub = gap_results[(gap_results['position'] == pos) &
                          gap_results['in_gap'] &
                          (gap_results['gap_length'] == gl)]
        if len(sub) > 0:
            print(f"  gap={gl}, pos={pos:10s}:  median = {sub['disp_core'].median():.4f} cm")

print("\nDone.")
