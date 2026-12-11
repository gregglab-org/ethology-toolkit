# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)

import os
import sys
import gc
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# this will define REPO_ROOT relative to wherever this script is running
# depends on all the data existing in the same file structure as our dropbox
REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))


# in interactive Rstudio session, you can define all these paths manually.
# Change REPO_ROOT to wherever your repo copy is located
# REPO_ROOT = 'C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar/'

POINTNET_CODE_ROOT = os.path.join(REPO_ROOT, 'analysis/01-pointnet/code/new_pointnet_model')
POINTNET_DATA_ROOT = os.path.join(REPO_ROOT, 'analysis/01-pointnet/data/raw/best_pointnet_tracking_results')
POINTNET_MODEL_PATH = os.path.join(REPO_ROOT, 'analysis/01-pointnet/models/pointnet_new_architecture_all_data.pt')
LANDMARK_LABELS_ROOT = os.path.join(REPO_ROOT, 'analysis/00-vision/data/raw/labeled_dataset/landmark_labels')
FIGURE_ROOT = os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures/isolated_displacement_test')

sys.path.insert(0, POINTNET_CODE_ROOT)
from pointnet_architecture import PointCorrectionNet
from mouse_data_utils import (
  load,
  trial_arena_from_name,
  read_DLC_label_csv,
  get_arena_circle
)

# PART_NAMES = [
#     'nose', 'head_center', 'ear_left', 'ear_right', 'neck',
#     'body_left', 'body_center', 'body_right',
#     'hip_left', 'hip_center', 'hip_right',
#     'tail_base', 'tail_center', 'tail_tip'
# ]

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



# data is not scaled to cm at this stage, in case I want to plot examples over images without reloading
def load_data(data_path):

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


def apply_large_displacement(xy_clean, frac_corrupted, sigma_large_cm):
    """
    Apply large noise to a random subset of keypoints, independently per frame.

    For each frame, a fraction `frac_corrupted` of the 14 keypoints are selected
    and displaced by i.i.d. Gaussian noise with std `sigma_large_cm`. Uncorrupted
    keypoints receive zero noise. All points remain "visible" (mask = 1) — the
    network doesn't know which are wrong.

    Noise is uncorrelated across frames. This isolates the geometric question
    (can the network identify and fix outlier keypoints using body-shape context?)
    without confounding temporal pattern detection.

    Returns:
        xy_corrupted:  (nframes, 14, 2) corrupted coordinates
        noise:         (nframes, 14, 2) noise that was added (zero for clean points)
        corrupted_mask: (nframes, 14) boolean — True for keypoints that received noise
    """
    nframes, npoints, _ = xy_clean.shape
    noise = np.zeros_like(xy_clean, dtype=np.float32)
    corrupted_mask = np.zeros((nframes, npoints), dtype=bool)

    n_corrupt = max(1, int(round(frac_corrupted * npoints)))

    for t in range(nframes):
        # Sample a fresh random subset of keypoints to corrupt each frame
        corrupt_indices = np.random.choice(npoints, size=n_corrupt, replace=False)
        corrupted_mask[t, corrupt_indices] = True

        # Generate large displacement noise for selected keypoints only
        noise[t, corrupt_indices] = (
            np.random.randn(n_corrupt, 2).astype(np.float32) * sigma_large_cm
        )

    xy_corrupted = xy_clean + noise
    return xy_corrupted, noise, corrupted_mask


def run_pointnet_single(model, xy_corrupted, device='cuda'):
    """
    Run PointNet on one clip. All points marked visible.
    Returns the final-layer output as numpy, shape (nframes - 2*TRIM, 14, 2).
    """
    xy_tensor = torch.tensor(xy_corrupted, device=device, dtype=torch.float32).unsqueeze(0)
    nframes, npoints, _ = xy_corrupted.shape
    mask = torch.ones((1, nframes, npoints), device=device, dtype=torch.float32)

    with torch.no_grad():
        xy_out_list = model(xy_tensor, mask)

    return xy_out_list[-1][0].cpu().numpy()


def compute_displacements_by_corruption(xy_clean, xy_corrupted, xy_out, corrupted_mask):
    """
    Per-keypoint per-frame Euclidean distance from clean reference,
    separated by whether the keypoint was corrupted or clean.
    Trims clean/corrupted/mask to match the shorter output.

    Returns:
        input_disp:    (out_frames, 14) in cm — displacement of corrupted input from clean
        output_disp:   (out_frames, 14) in cm — displacement of model output from clean
        mask_trimmed:  (out_frames, 14) boolean — True for corrupted keypoints
    """
    out_frames = xy_out.shape[0]
    total_frames = xy_clean.shape[0]
    trim = (total_frames - out_frames) // 2

    clean_trimmed = xy_clean[trim:trim + out_frames]
    corrupted_trimmed = xy_corrupted[trim:trim + out_frames]
    mask_trimmed = corrupted_mask[trim:trim + out_frames]

    input_disp = np.linalg.norm(corrupted_trimmed - clean_trimmed, axis=-1)
    output_disp = np.linalg.norm(xy_out - clean_trimmed, axis=-1)

    return input_disp, output_disp, mask_trimmed


def run_large_displacement_test(model, data_dict, arena_scales,
                                frac_levels, sigma_levels,
                                n_clips_per_condition=200, nframes=24,
                                device='cuda'):
    """
    Run the full large-displacement sweep. For each (frac, sigma) combination,
    sample clips, corrupt a random subset of keypoints with i.i.d. noise,
    run the model, and collect displacement measurements separated by
    corrupted vs. clean keypoints.
    """

    all_input_disp = []
    all_output_disp = []
    all_is_corrupted = []
    all_frac = []
    all_sigma = []
    all_part_idx = []

    for frac in frac_levels:
        for sigma in sigma_levels:
            label = f"  frac={frac:.1f}, σ={sigma:.2f} cm"
            print(label)

            clips_list = sample_scaled_data_clips(
                data_dict, arena_scales,
                nclips=n_clips_per_condition, nframes=nframes
            )

            for ci in range(len(clips_list)):
                xy_clean = clips_list[ci]
                xy_corrupted, noise, corrupted_mask = apply_large_displacement(
                    xy_clean, frac, sigma
                )
                xy_out = run_pointnet_single(model, xy_corrupted, device=device)

                input_disp, output_disp, mask_trimmed = compute_displacements_by_corruption(
                    xy_clean, xy_corrupted, xy_out, corrupted_mask
                )

                n_pts = input_disp.size
                all_input_disp.append(input_disp.ravel())
                all_output_disp.append(output_disp.ravel())
                all_is_corrupted.append(mask_trimmed.ravel())
                all_frac.append(np.full(n_pts, frac))
                all_sigma.append(np.full(n_pts, sigma))
                part_idx = np.tile(np.arange(14), (input_disp.shape[0], 1))
                all_part_idx.append(part_idx.ravel())

    results = {
        'frac_levels': frac_levels,
        'sigma_levels': sigma_levels,
        'all_input_disp': np.concatenate(all_input_disp),
        'all_output_disp': np.concatenate(all_output_disp),
        'all_is_corrupted': np.concatenate(all_is_corrupted),
        'all_frac': np.concatenate(all_frac),
        'all_sigma': np.concatenate(all_sigma),
        'all_part_idx': np.concatenate(all_part_idx),
    }
    return results


def compute_per_condition_stats(results, part_filter=None):
    """Compute summary stats split by corrupted vs. clean keypoints for each condition."""
    x = results['all_input_disp']
    y = results['all_output_disp']
    is_corr = results['all_is_corrupted']
    fracs = results['all_frac']
    sigmas = results['all_sigma']

    mask = np.ones(len(x), dtype=bool)
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)

    stats = []
    for frac in results['frac_levels']:
        for sigma in results['sigma_levels']:
            cond = mask & (fracs == frac) & (sigmas == sigma)

            for corrupted_flag, label in [(True, 'corrupted'), (False, 'clean')]:
                sel = cond & (is_corr == corrupted_flag)
                if sel.sum() == 0:
                    continue

                xi, yi = x[sel], y[sel]
                ratios = yi / np.maximum(xi, 1e-10)
                recovery = (yi < 0.5 * xi).mean() if corrupted_flag else np.nan

                stats.append({
                    'frac': frac,
                    'sigma': sigma,
                    'point_type': label,
                    'n': int(sel.sum()),
                    'input_median': np.median(xi),
                    'output_median': np.median(yi),
                    'output_q25': np.percentile(yi, 25),
                    'output_q75': np.percentile(yi, 75),
                    'ratio_median': np.median(ratios),
                    'ratio_q25': np.percentile(ratios, 25),
                    'ratio_q75': np.percentile(ratios, 75),
                    'recovery_rate': recovery,
                })
    return stats


# ── load the model and data ─────────────────────────────────────────────────
data_dict = load_data(POINTNET_DATA_ROOT)

# Model architecture hyperparameters (must match saved weights)
MODEL_DIM = 768
MAX_FRAMES = 32
model = load_model(POINTNET_MODEL_PATH, MODEL_DIM, MAX_FRAMES)

#TODO - move this landmark reading code to a utils module?
# it depends on other code in a utils module anyway
# Landmark labels are used to get the size of the arenas in cm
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


# ── Run the test ────────────────────────────────────────────────────────────
# Fraction of keypoints corrupted per frame.
# For reference, 14 keypoints total: frac=0.3 → ~4 corrupted keypoints.
FRAC_LEVELS = np.array([0.1, 0.2, 0.3, 0.5, 0.7])

# Large displacement sigma levels in centimeters.
# A mouse body is roughly 3-4 cm nose-to-tail-base,
# so sigma=1.0 cm is a very large displacement.
SIGMA_LEVELS_CM = np.array([0.5, 1, 2, 4, 8])

displacement_results = run_large_displacement_test(
  model, data_dict, arena_scales,
  frac_levels=FRAC_LEVELS,
  sigma_levels=SIGMA_LEVELS_CM,
  n_clips_per_condition=2000, nframes=24
)


# ── Figures ─────────────────────────────────────────────────────────────────

def plot_paired_violins(results, sigma_select=0.5, part_filter=None, save_path=None):
    """
    Panel A — Paired violin/box plots.
    At each fraction level, show output displacement for corrupted (red)
    vs. clean (blue) keypoints. Fixes sigma at one representative level.
    """

    y = results['all_output_disp']
    is_corr = results['all_is_corrupted']
    fracs = results['all_frac']
    sigmas = results['all_sigma']

    mask = (sigmas == sigma_select)
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)

    frac_levels = results['frac_levels']

    fig, ax = plt.subplots(figsize=(8, 5))

    positions_corr = []
    positions_clean = []
    data_corr = []
    data_clean = []

    width = 0.35
    for i, frac in enumerate(frac_levels):
        cond = mask & (fracs == frac)

        sel_corr = cond & is_corr
        sel_clean = cond & ~is_corr

        if sel_corr.sum() > 0:
            data_corr.append(y[sel_corr])
            positions_corr.append(i - width / 2)
        if sel_clean.sum() > 0:
            data_clean.append(y[sel_clean])
            positions_clean.append(i + width / 2)

    vp_corr = ax.violinplot(data_corr, positions=positions_corr, widths=width,
                             showmedians=True, showextrema=False)
    vp_clean = ax.violinplot(data_clean, positions=positions_clean, widths=width,
                              showmedians=True, showextrema=False)

    # Color the violins
    for body in vp_corr['bodies']:
        body.set_facecolor('#E64B35')
        body.set_alpha(0.6)
    vp_corr['cmedians'].set_color('#E64B35')

    for body in vp_clean['bodies']:
        body.set_facecolor('#3C5488')
        body.set_alpha(0.6)
    vp_clean['cmedians'].set_color('#3C5488')

    ax.set_xticks(range(len(frac_levels)))
    ax.set_xticklabels([f'{f:.0%}' for f in frac_levels])
    ax.set_xlabel('Fraction of keypoints corrupted')
    ax.set_ylabel('Output displacement from clean reference (cm)')
    ax.set_title(f'Selective error correction (σ = {sigma_select} cm)')
    ax.set_yscale('log')

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#E64B35', alpha=0.6, label='Corrupted keypoints'),
                       Patch(facecolor='#3C5488', alpha=0.6, label='Clean keypoints')]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_before_after_scatter(results, frac_select=0.3, sigma_select=0.5, part_filter=None, save_path=None):
    """
    Panel B — Before/after scatter at one representative condition.

    Main axes (log-log): corrupted keypoints only.
      x = input displacement, y = output displacement, identity line for reference.
    Inset histogram: output displacement distribution for clean keypoints,
      showing the network leaves uncorrupted points undisturbed.

    Clean keypoints have input displacement ≡ 0 (no noise added) so they
    cannot appear on a log-scaled x-axis. The inset is the honest way to
    show both messages in one figure.
    """

    x = results['all_input_disp']
    y = results['all_output_disp']
    is_corr = results['all_is_corrupted']
    fracs = results['all_frac']
    sigmas = results['all_sigma']

    cond = (fracs == frac_select) & (sigmas == sigma_select)
    if part_filter is not None:
        cond = cond & np.isin(results['all_part_idx'], part_filter)

    idx = np.where(cond)[0]

    x_sel = x[idx]
    y_sel = y[idx]
    is_corr_sel = is_corr[idx]

    # ── Main scatter: corrupted keypoints only ──────────────────────────
    pos_corr = is_corr_sel & (x_sel > 1e-6) & (y_sel > 1e-6)

    # Subsample corrupted points if too many
    max_pts = 50000
    corr_idx = np.where(pos_corr)[0]
    if len(corr_idx) > max_pts:
        corr_idx = np.random.choice(corr_idx, size=max_pts, replace=False)

    fig, ax = plt.subplots(figsize=(6, 5.5))

    ax.scatter(x_sel[corr_idx], y_sel[corr_idx],
               s=2, alpha=0.15, color='#E64B35', rasterized=True)

    ax.set_xscale('log')
    ax.set_yscale('log')

    # Identity line
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]),
            max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, '--', color='black', alpha=0.5, lw=1.5, label='y = x (no correction)')
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    # Running median for corrupted points
    log_x = np.log10(x_sel[corr_idx])
    edges = np.linspace(np.percentile(log_x, 1), np.percentile(log_x, 99), 30)
    centers = (edges[:-1] + edges[1:]) / 2
    med, q25, q75 = [], [], []
    for i in range(len(edges) - 1):
        in_bin = (log_x >= edges[i]) & (log_x < edges[i+1])
        yvals = y_sel[corr_idx][in_bin]
        if in_bin.sum() > 10:
            med.append(np.median(yvals))
            q25.append(np.percentile(yvals, 25))
            q75.append(np.percentile(yvals, 75))
        else:
            med.append(np.nan); q25.append(np.nan); q75.append(np.nan)

    bx = 10**centers
    med, q25, q75 = np.array(med), np.array(q25), np.array(q75)
    ok = ~np.isnan(med)
    ax.plot(bx[ok], med[ok], '-', color='cyan', lw=2, label='Median (corrupted)')
    ax.fill_between(bx[ok], q25[ok], q75[ok], color='cyan', alpha=0.15)

    ax.set_xlabel('Input displacement (cm)')
    ax.set_ylabel('Output displacement (cm)')
    ax.set_title(f'Selective error repair (p={frac_select:.0%}, σ={sigma_select} cm)')
    ax.legend(loc='upper left', fontsize=9)
    ax.set_aspect('equal')

    # ── Inset: clean-keypoint output displacement ───────────────────────
    clean_output = y_sel[~is_corr_sel]
    # Remove exact zeros for histogram (rare edge cases)
    clean_output = clean_output[clean_output > 1e-10]

    if len(clean_output) > 0:
        ax_inset = ax.inset_axes([0.55, 0.05, 0.42, 0.30])  # [x, y, width, height] in axes coords
        ax_inset.hist(clean_output, bins=50, color='#3C5488', alpha=0.7, edgecolor='none')
        ax_inset.set_xlabel('Output disp. (cm)', fontsize=7)
        ax_inset.set_ylabel('Count', fontsize=7)
        ax_inset.set_title('Clean keypoints', fontsize=8, fontweight='bold', color='#3C5488')
        ax_inset.tick_params(labelsize=6)

        # Annotate median
        med_clean = np.median(clean_output)
        ax_inset.axvline(med_clean, color='black', ls='--', lw=1, alpha=0.7)
        ax_inset.text(med_clean, ax_inset.get_ylim()[1] * 0.85,
                      f'  med={med_clean:.3f}', fontsize=6, va='top')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_recovery_rate(stats, save_path=None):
    """
    Recovery rate (fraction of corrupted points where output < 0.5 × input)
    vs. fraction corrupted, with one line per sigma level.
    """

    df = pd.DataFrame(stats)
    df_corr = df[df['point_type'] == 'corrupted']

    fig, ax = plt.subplots(figsize=(6, 4))

    sigma_levels = sorted(df_corr['sigma'].unique())
    colors = ['#4DBBD5', '#3C5488', '#E64B35']

    for sigma, color in zip(sigma_levels, colors[:len(sigma_levels)]):
        sub = df_corr[df_corr['sigma'] == sigma].sort_values('frac')
        ax.plot(sub['frac'], sub['recovery_rate'], 'o-', color=color, lw=2, ms=6,
                label=f'σ = {sigma} cm')

    ax.set_xlabel('Fraction of keypoints corrupted')
    ax.set_ylabel('Recovery rate\n(output < 50% of input error)')
    ax.set_title('Large displacement recovery rate')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_output_median_summary(stats, save_path=None):
    """
    Median output displacement for corrupted vs. clean keypoints
    across all (frac, sigma) conditions. Grouped bar chart.
    """

    df = pd.DataFrame(stats)

    fig, axes = plt.subplots(1, len(df['sigma'].unique()), figsize=(5 * len(df['sigma'].unique()), 4),
                              sharey=True)
    if not hasattr(axes, '__len__'):
        axes = [axes]

    sigma_levels = sorted(df['sigma'].unique())

    for ax, sigma in zip(axes, sigma_levels):
        sub = df[df['sigma'] == sigma]
        frac_levels = sorted(sub['frac'].unique())

        x_pos = np.arange(len(frac_levels))
        width = 0.35

        corr_vals = []
        clean_vals = []
        for frac in frac_levels:
            row_c = sub[(sub['frac'] == frac) & (sub['point_type'] == 'corrupted')]
            row_cl = sub[(sub['frac'] == frac) & (sub['point_type'] == 'clean')]
            corr_vals.append(row_c['output_median'].values[0] if len(row_c) else 0)
            clean_vals.append(row_cl['output_median'].values[0] if len(row_cl) else 0)

        ax.bar(x_pos - width/2, corr_vals, width, color='#E64B35', alpha=0.7, label='Corrupted')
        ax.bar(x_pos + width/2, clean_vals, width, color='#3C5488', alpha=0.7, label='Clean')

        ax.set_xticks(x_pos)
        ax.set_xticklabels([f'{f:.0%}' for f in frac_levels])
        ax.set_xlabel('Fraction corrupted')
        ax.set_title(f'σ = {sigma} cm')
        ax.legend(fontsize=8)

    axes[0].set_ylabel('Median output displacement (cm)')
    fig.suptitle('Selective error correction — median output by condition', fontweight='bold', y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


# ── Generate figures ────────────────────────────────────────────────────────
# Exclude tail points from statistics (indices 0-11 = nose through tail_base)
part_indices = list(range(12))

per_condition_stats = compute_per_condition_stats(displacement_results, part_filter=part_indices)

fig_path = None #os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures/large_displacement_violins.pdf')
# fig1 = plot_paired_violins(displacement_results, sigma_select=.5,
#                            part_filter=part_indices, save_path=fig_path)

# fig_path = os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures/large_displacement_scatter.pdf')
# fig2 = plot_before_after_scatter(displacement_results, frac_select=0.3, sigma_select=0.5,
#                                   part_filter=part_indices, save_path=fig_path)

# fig_path = os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures/large_displacement_recovery.pdf')
# fig3 = plot_recovery_rate(per_condition_stats, save_path=fig_path)

# fig_path = os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures/large_displacement_summary.pdf')
# fig4 = plot_output_median_summary(per_condition_stats, save_path=fig_path)


# ── New consolidated figures ────────────────────────────────────────────────
# These pool across all (frac, sigma) conditions so each figure shows the
# full picture without requiring separate panels per parameter value.


def plot_selective_correction_hexbin(results, part_filter=None, save_path=None):
    """
    Pooled hexbin scatter — the large-displacement analog of the jitter
    compression scatter, showing everything in one panel.

    Main axes (log-log): corrupted keypoints pooled across ALL (frac, sigma)
    conditions. The sweep just populates different regions of the input-
    displacement continuum. Hexbin density + running median + IQR band +
    identity line.

    Inset histogram: output displacement for clean keypoints (pooled),
    showing the network does not disturb uncorrupted points.
    """

    x = results['all_input_disp']
    y = results['all_output_disp']
    is_corr = results['all_is_corrupted']

    mask = np.ones(len(x), dtype=bool)
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)

    # ── Main axes: corrupted keypoints ──────────────────────────────────
    sel_corr = mask & is_corr & (x > 1e-6) & (y > 1e-6)
    xc, yc = x[sel_corr], y[sel_corr]

    fig, ax = plt.subplots(figsize=(6, 5.5))

    hb = ax.hexbin(xc, yc, xscale='log', yscale='log', gridsize=80,
                   cmap='inferno', mincnt=1, linewidths=0.1,
                   norm=mcolors.LogNorm())

    # Identity line
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]),
            max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, '--', color='white', alpha=0.7, lw=1.5,
            label='y = x (no correction)')
    ax.set_xlim(lims); ax.set_ylim(lims)

    # Running median + IQR
    log_x = np.log10(xc)
    edges = np.linspace(np.percentile(log_x, 1), np.percentile(log_x, 99), 30)
    centers = (edges[:-1] + edges[1:]) / 2
    med, q25, q75 = [], [], []
    for i in range(len(edges) - 1):
        in_bin = (log_x >= edges[i]) & (log_x < edges[i+1])
        if in_bin.sum() > 10:
            med.append(np.median(yc[in_bin]))
            q25.append(np.percentile(yc[in_bin], 25))
            q75.append(np.percentile(yc[in_bin], 75))
        else:
            med.append(np.nan); q25.append(np.nan); q75.append(np.nan)

    bx = 10**centers
    med, q25, q75 = np.array(med), np.array(q25), np.array(q75)
    ok = ~np.isnan(med)
    ax.plot(bx[ok], med[ok], '-', color='cyan', lw=2, label='Median output')
    ax.fill_between(bx[ok], q25[ok], q75[ok], color='cyan', alpha=0.15)

    fig.colorbar(hb, ax=ax, shrink=0.8, label='Count')
    ax.set_xlabel('Input displacement (cm)')
    ax.set_ylabel('Output displacement (cm)')
    ax.set_title('PointNet selective error correction\n(corrupted keypoints, all conditions pooled)')
    ax.legend(loc='upper left', fontsize=9)
    ax.set_aspect('equal')

    # ── Inset: clean-keypoint output displacement ───────────────────────
    sel_clean = mask & ~is_corr
    clean_output = y[sel_clean]
    clean_output = clean_output[clean_output > 1e-10]

    if len(clean_output) > 0:
        ax_inset = ax.inset_axes([0.55, 0.05, 0.42, 0.28])
        ax_inset.hist(clean_output, bins=60, color='#3C5488', alpha=0.7,
                      edgecolor='none')
        ax_inset.set_xlabel('Output disp. (cm)', fontsize=7)
        ax_inset.set_ylabel('Count', fontsize=7)
        ax_inset.set_title('Clean keypoints', fontsize=8,
                           fontweight='bold', color='#3C5488')
        ax_inset.tick_params(labelsize=6)
        med_clean = np.median(clean_output)
        ax_inset.axvline(med_clean, color='black', ls='--', lw=1, alpha=0.7)
        ax_inset.text(med_clean, ax_inset.get_ylim()[1] * 0.85,
                      f'  med={med_clean:.3f}', fontsize=6, va='top')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_compression_and_collateral(results, part_filter=None, n_bins=12, save_path=None):
    """
    Two-row figure that tells the full story in one place.

    Top row — Compression ratio by input displacement bin.
      Pools all (frac, sigma) conditions. Bins corrupted keypoints by their
      input displacement (log-spaced). Within each bin, box shows the
      distribution of compression ratio (output / input). Horizontal line
      at 1.0. Shows how aggressively the network corrects as a function of
      how far off the point was.

    Bottom row — Collateral damage (clean-keypoint output displacement)
      by fraction corrupted.
      Pools across sigma. Bins clean keypoints by the fraction of OTHER
      points that were corrupted in the same frame. Box/violin shows the
      distribution of output displacement for the clean points. This answers:
      "as more of the skeleton is wrong, does the network start misplacing
      the good points too?"
    """

    x = results['all_input_disp']
    y = results['all_output_disp']
    is_corr = results['all_is_corrupted']
    fracs = results['all_frac']

    mask = np.ones(len(x), dtype=bool)
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8, 7.5))

    # ── Top: compression ratio by input displacement bin ────────────────
    sel_corr = mask & is_corr & (x > 1e-6)
    xc = x[sel_corr]
    yc = y[sel_corr]
    ratios = yc / np.maximum(xc, 1e-10)

    log_x = np.log10(xc)
    edges = np.linspace(np.percentile(log_x, 1), np.percentile(log_x, 99), n_bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    bin_data = []
    bin_labels = []
    bin_positions = []
    for i in range(len(edges) - 1):
        in_bin = (log_x >= edges[i]) & (log_x < edges[i+1])
        if in_bin.sum() > 20:
            bin_data.append(ratios[in_bin])
            bin_labels.append(f'{10**centers[i]:.2f}')
            bin_positions.append(centers[i])

    bp = ax_top.boxplot(bin_data, positions=bin_positions, widths=0.08,
                        patch_artist=True, showfliers=False,
                        medianprops=dict(color='black', lw=1.5))
    for patch in bp['boxes']:
        patch.set_facecolor('#E64B35')
        patch.set_alpha(0.6)

    ax_top.axhline(1.0, ls='--', color='gray', alpha=0.6, lw=1, label='No improvement')
    ax_top.set_xlabel('Input displacement (cm, log scale)')
    ax_top.set_ylabel('Compression ratio\n(output / input)')
    ax_top.set_title('Correction strength vs. displacement magnitude')
    ax_top.legend(fontsize=9, loc='upper right')

    # Make x tick labels readable
    tick_pos = [p for p in bin_positions[::2]]
    tick_lab = [f'{10**p:.2f}' for p in tick_pos]
    ax_top.set_xticks(tick_pos)
    ax_top.set_xticklabels(tick_lab)

    # ── Bottom: collateral damage by fraction corrupted ─────────────────
    sel_clean = mask & ~is_corr
    y_clean = y[sel_clean]
    fracs_clean = fracs[sel_clean]

    frac_levels = sorted(np.unique(results['frac_levels']))

    clean_data = []
    clean_labels = []
    for frac in frac_levels:
        vals = y_clean[fracs_clean == frac]
        if len(vals) > 0:
            clean_data.append(vals)
            clean_labels.append(f'{frac:.0%}')

    bp2 = ax_bot.boxplot(clean_data, positions=range(len(clean_data)),
                         widths=0.5, patch_artist=True, showfliers=False,
                         medianprops=dict(color='black', lw=1.5))
    for patch in bp2['boxes']:
        patch.set_facecolor('#3C5488')
        patch.set_alpha(0.6)

    ax_bot.set_xticks(range(len(clean_labels)))
    ax_bot.set_xticklabels(clean_labels)
    ax_bot.set_xlabel('Fraction of keypoints corrupted (in same frame)')
    ax_bot.set_ylabel('Output displacement of\nclean keypoints (cm)')
    ax_bot.set_title('Collateral disturbance to uncorrupted keypoints')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_recovery_heatmap(results, part_filter=None, threshold=0.5, save_path=None):
    """
    Recovery rate as a heatmap over the full (frac × sigma) grid.
    One figure, every condition visible at once.

    Each cell = fraction of corrupted keypoints where
    output_displacement < threshold × input_displacement.
    x-axis = sigma, y-axis = fraction corrupted.
    Annotated with the rate value in each cell.
    """

    x = results['all_input_disp']
    y = results['all_output_disp']
    is_corr = results['all_is_corrupted']
    fracs = results['all_frac']
    sigmas = results['all_sigma']

    mask = np.ones(len(x), dtype=bool)
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)

    frac_levels = sorted(results['frac_levels'])
    sigma_levels = sorted(results['sigma_levels'])

    rate_matrix = np.full((len(frac_levels), len(sigma_levels)), np.nan)

    for fi, frac in enumerate(frac_levels):
        for si, sigma in enumerate(sigma_levels):
            sel = mask & is_corr & (fracs == frac) & (sigmas == sigma) & (x > 1e-6)
            if sel.sum() > 0:
                rate_matrix[fi, si] = (y[sel] < threshold * x[sel]).mean()

    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(rate_matrix, cmap='RdYlGn', vmin=0, vmax=1,
                   aspect='auto', origin='lower')

    # Annotate cells
    for fi in range(len(frac_levels)):
        for si in range(len(sigma_levels)):
            val = rate_matrix[fi, si]
            if not np.isnan(val):
                color = 'white' if val < 0.4 or val > 0.85 else 'black'
                ax.text(si, fi, f'{val:.2f}', ha='center', va='center',
                        fontsize=10, fontweight='bold', color=color)

    ax.set_xticks(range(len(sigma_levels)))
    ax.set_xticklabels([f'{s:.1f}' for s in sigma_levels])
    ax.set_yticks(range(len(frac_levels)))
    ax.set_yticklabels([f'{f:.0%}' for f in frac_levels])
    ax.set_xlabel('Displacement σ (cm)')
    ax.set_ylabel('Fraction of keypoints corrupted')
    ax.set_title(f'Recovery rate (output < {threshold:.0%} of input error)')
    fig.colorbar(im, ax=ax, shrink=0.8, label='Recovery rate')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_displacement_heatmap(results, part_filter=None, save_path=None):
    """
    Heatmap of median output displacement (log-scaled color) for corrupted
    keypoints across the full (frac × sigma) grid. Each cell annotated with
    the median value in cm. Color scale is log so that both small and large
    displacements are visually distinguishable.
    """

    x = results['all_input_disp']
    y = results['all_output_disp']
    is_corr = results['all_is_corrupted']
    fracs = results['all_frac']
    sigmas = results['all_sigma']

    mask = np.ones(len(x), dtype=bool)
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)

    frac_levels = sorted(results['frac_levels'])
    sigma_levels = sorted(results['sigma_levels'])

    med_matrix = np.full((len(frac_levels), len(sigma_levels)), np.nan)

    for fi, frac in enumerate(frac_levels):
        for si, sigma in enumerate(sigma_levels):
            sel = mask & is_corr & (fracs == frac) & (sigmas == sigma)
            if sel.sum() > 0:
                med_matrix[fi, si] = np.median(y[sel])

    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(med_matrix, cmap='magma_r',
                   norm=mcolors.LogNorm(vmin=np.nanmin(med_matrix[med_matrix > 0]),
                                        vmax=np.nanmax(med_matrix)),
                   aspect='auto', origin='lower')

    for fi in range(len(frac_levels)):
        for si in range(len(sigma_levels)):
            val = med_matrix[fi, si]
            if not np.isnan(val):
                log_val = np.log10(val)
                log_range = np.log10(np.nanmax(med_matrix)) - np.log10(np.nanmin(med_matrix[med_matrix > 0]))
                log_min = np.log10(np.nanmin(med_matrix[med_matrix > 0]))
                frac_through = (log_val - log_min) / log_range if log_range > 0 else 0.5
                color = 'white' if frac_through > 0.5 else 'black'
                ax.text(si, fi, f'{val:.3f}', ha='center', va='center',
                        fontsize=9, fontweight='bold', color=color)

    ax.set_xticks(range(len(sigma_levels)))
    ax.set_xticklabels([f'{s:.1f}' for s in sigma_levels])
    ax.set_yticks(range(len(frac_levels)))
    ax.set_yticklabels([f'{f:.0%}' for f in frac_levels])
    ax.set_xlabel('Displacement σ (cm)')
    ax.set_ylabel('Fraction of keypoints corrupted')
    ax.set_title('Median output displacement — corrupted keypoints (cm)')
    fig.colorbar(im, ax=ax, shrink=0.8, label='Median output disp. (cm)')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_displacement_heatmap_with_iqr(results, part_filter=None, save_path=None):
    """
    Same grid as plot_displacement_heatmap, but each cell shows more of the
    distribution: a mini horizontal error bar spanning the IQR (q25-q75),
    with a dot at the median. Color of the cell background encodes the median
    (log scale). The error bar length encodes spread.

    This packs three numbers per cell (q25, median, q75) without text clutter.
    """

    x = results['all_input_disp']
    y = results['all_output_disp']
    is_corr = results['all_is_corrupted']
    fracs = results['all_frac']
    sigmas = results['all_sigma']

    mask = np.ones(len(x), dtype=bool)
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)

    frac_levels = sorted(results['frac_levels'])
    sigma_levels = sorted(results['sigma_levels'])

    med_matrix = np.full((len(frac_levels), len(sigma_levels)), np.nan)
    q25_matrix = np.full_like(med_matrix, np.nan)
    q75_matrix = np.full_like(med_matrix, np.nan)

    for fi, frac in enumerate(frac_levels):
        for si, sigma in enumerate(sigma_levels):
            sel = mask & is_corr & (fracs == frac) & (sigmas == sigma)
            if sel.sum() > 0:
                vals = y[sel]
                med_matrix[fi, si] = np.median(vals)
                q25_matrix[fi, si] = np.percentile(vals, 25)
                q75_matrix[fi, si] = np.percentile(vals, 75)

    fig, ax = plt.subplots(figsize=(7, 5))

    # Background color: median on log scale
    im = ax.imshow(med_matrix, cmap='magma_r',
                   norm=mcolors.LogNorm(vmin=np.nanmin(med_matrix[med_matrix > 0]),
                                        vmax=np.nanmax(med_matrix)),
                   aspect='auto', origin='lower')

    # Overlay: mini error bars showing IQR within each cell.
    # Bar lengths globally normalized so they are comparable across cells.
    global_max_iqr = np.nanmax(q75_matrix - q25_matrix)

    for fi in range(len(frac_levels)):
        for si in range(len(sigma_levels)):
            med_val = med_matrix[fi, si]
            q25_val = q25_matrix[fi, si]
            q75_val = q75_matrix[fi, si]
            if np.isnan(med_val):
                continue

            iqr = q75_val - q25_val
            # Bar half-width in cell units (max 0.4 = fills 80% of cell)
            half_w = 0.4 * (iqr / global_max_iqr) if global_max_iqr > 0 else 0

            # Choose color for contrast
            log_val = np.log10(med_val)
            log_range = np.log10(np.nanmax(med_matrix)) - np.log10(np.nanmin(med_matrix[med_matrix > 0]))
            log_min = np.log10(np.nanmin(med_matrix[med_matrix > 0]))
            frac_through = (log_val - log_min) / log_range if log_range > 0 else 0.5
            bar_color = 'white' if frac_through > 0.5 else 'black'

            # Horizontal IQR bar
            ax.plot([si - half_w, si + half_w], [fi, fi],
                    color=bar_color, lw=2.5, solid_capstyle='round')
            # Median dot
            ax.plot(si, fi, 'o', color=bar_color, ms=5, zorder=5)

            # Small text: median value
            ax.text(si, fi + 0.35, f'{med_val:.2f}', ha='center', va='bottom',
                    fontsize=6.5, color=bar_color, fontweight='bold')

    ax.set_xticks(range(len(sigma_levels)))
    ax.set_xticklabels([f'{s:.1f}' for s in sigma_levels])
    ax.set_yticks(range(len(frac_levels)))
    ax.set_yticklabels([f'{f:.0%}' for f in frac_levels])
    ax.set_xlabel('Displacement σ (cm)')
    ax.set_ylabel('Fraction of keypoints corrupted')
    ax.set_title('Output displacement — corrupted keypoints\n(color = median, bar = IQR)')
    fig.colorbar(im, ax=ax, shrink=0.8, label='Median output disp. (cm)')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_split_heatmap(results, part_filter=None, save_path=None):
    """
    Split-cell heatmap: each cell is divided left/right.
    Left half = corrupted-keypoint median output displacement.
    Right half = clean-keypoint median output displacement.
    Both on the same log color scale.

    This packs the correction AND collateral stories into a single grid.
    A wide gap between left and right colors in a cell means the network
    is selectively correcting corrupted points without disturbing clean ones.
    If the right halves start warming up at high frac/sigma, the network is
    introducing collateral damage.
    """

    x = results['all_input_disp']
    y = results['all_output_disp']
    is_corr = results['all_is_corrupted']
    fracs = results['all_frac']
    sigmas = results['all_sigma']

    mask = np.ones(len(x), dtype=bool)
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)

    frac_levels = sorted(results['frac_levels'])
    sigma_levels = sorted(results['sigma_levels'])

    corr_matrix = np.full((len(frac_levels), len(sigma_levels)), np.nan)
    clean_matrix = np.full_like(corr_matrix, np.nan)

    for fi, frac in enumerate(frac_levels):
        for si, sigma in enumerate(sigma_levels):
            cond = mask & (fracs == frac) & (sigmas == sigma)
            sel_c = cond & is_corr
            sel_cl = cond & ~is_corr
            if sel_c.sum() > 0:
                corr_matrix[fi, si] = np.median(y[sel_c])
            if sel_cl.sum() > 0:
                clean_matrix[fi, si] = np.median(y[sel_cl])

    # Shared color scale across both halves
    all_vals = np.concatenate([corr_matrix[~np.isnan(corr_matrix)],
                                clean_matrix[~np.isnan(clean_matrix)]])
    vmin = np.min(all_vals[all_vals > 0])
    vmax = np.max(all_vals)
    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)
    cmap = plt.cm.magma_r

    fig, ax = plt.subplots(figsize=(7.5, 5))

    # Draw split rectangles manually
    from matplotlib.patches import Rectangle

    for fi in range(len(frac_levels)):
        for si in range(len(sigma_levels)):
            c_val = corr_matrix[fi, si]
            cl_val = clean_matrix[fi, si]

            if not np.isnan(c_val):
                color_c = cmap(norm(c_val))
                rect = Rectangle((si - 0.5, fi - 0.5), 0.5, 1.0,
                                  facecolor=color_c, edgecolor='white', lw=0.5)
                ax.add_patch(rect)
                txt_color = 'white' if norm(c_val) > 0.5 else 'black'
                ax.text(si - 0.25, fi, f'{c_val:.2f}', ha='center', va='center',
                        fontsize=7, fontweight='bold', color=txt_color)

            if not np.isnan(cl_val):
                color_cl = cmap(norm(cl_val))
                rect = Rectangle((si, fi - 0.5), 0.5, 1.0,
                                  facecolor=color_cl, edgecolor='white', lw=0.5)
                ax.add_patch(rect)
                txt_color = 'white' if norm(cl_val) > 0.5 else 'black'
                ax.text(si + 0.25, fi, f'{cl_val:.2f}', ha='center', va='center',
                        fontsize=7, fontweight='bold', color=txt_color)

    ax.set_xlim(-0.5, len(sigma_levels) - 0.5)
    ax.set_ylim(-0.5, len(frac_levels) - 0.5)
    ax.set_xticks(range(len(sigma_levels)))
    ax.set_xticklabels([f'{s:.1f}' for s in sigma_levels])
    ax.set_yticks(range(len(frac_levels)))
    ax.set_yticklabels([f'{f:.0%}' for f in frac_levels])
    ax.set_xlabel('Displacement σ (cm)')
    ax.set_ylabel('Fraction of keypoints corrupted')
    ax.set_title('Output displacement (cm) — Left: corrupted, Right: clean')

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.8, label='Median output disp. (cm)')

    # Legend labels for left/right
    ax.text(0.01, 1.02, 'Left half = corrupted keypoints',
            transform=ax.transAxes, fontsize=8, color='#E64B35', fontweight='bold')
    ax.text(0.99, 1.02, 'Right half = clean keypoints',
            transform=ax.transAxes, fontsize=8, color='#3C5488',
            fontweight='bold', ha='right')

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_error_vs_sigma_by_frac(results, part_filter=None, save_path=None):
    """
    Single-panel summary: output error vs. corruption σ, with one line
    per fraction level. Corrupted-point lines are solid with markers;
    clean-point (collateral) lines are dashed, same color, no markers.

    This is the large-displacement analog of plot_error_vs_sigma in the
    jitter test — but extended to show multiple fraction levels and both
    point types on one set of axes.

    x-axis: σ (cm) — shared across all lines
    y-axis: median per-keypoint output displacement (cm)
    Each fraction level gets a distinct color. Solid = corrupted points
    (IQR shading), dashed = clean points (IQR shading, lighter).
    """

    x = results['all_input_disp']
    y = results['all_output_disp']
    is_corr = results['all_is_corrupted']
    fracs_arr = results['all_frac']
    sigmas_arr = results['all_sigma']

    mask = np.ones(len(x), dtype=bool)
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)

    frac_levels = sorted(results['frac_levels'])
    sigma_levels = sorted(results['sigma_levels'])

    # Color palette — enough distinct colors for up to 7 fraction levels
    palette = ['#4DBBD5', '#00A087', '#E64B35', '#3C5488', '#F39B7F', '#8491B4', '#B09C85']

    fig, ax = plt.subplots(figsize=(7, 5))

    for fi, frac in enumerate(frac_levels):
        color = palette[fi % len(palette)]

        corr_med, corr_q25, corr_q75 = [], [], []
        clean_med, clean_q25, clean_q75 = [], [], []

        for sigma in sigma_levels:
            cond = mask & (fracs_arr == frac) & (sigmas_arr == sigma)

            # Corrupted points
            sel_c = cond & is_corr
            yc = y[sel_c]
            if len(yc) > 0:
                corr_med.append(np.median(yc))
                corr_q25.append(np.percentile(yc, 25))
                corr_q75.append(np.percentile(yc, 75))
            else:
                corr_med.append(np.nan); corr_q25.append(np.nan); corr_q75.append(np.nan)

            # Clean points
            sel_cl = cond & ~is_corr
            ycl = y[sel_cl]
            if len(ycl) > 0:
                clean_med.append(np.median(ycl))
                clean_q25.append(np.percentile(ycl, 25))
                clean_q75.append(np.percentile(ycl, 75))
            else:
                clean_med.append(np.nan); clean_q25.append(np.nan); clean_q75.append(np.nan)

        corr_med = np.array(corr_med)
        corr_q25 = np.array(corr_q25)
        corr_q75 = np.array(corr_q75)
        clean_med = np.array(clean_med)
        clean_q25 = np.array(clean_q25)
        clean_q75 = np.array(clean_q75)

        # Corrupted: solid line, markers, IQR band
        ax.fill_between(sigma_levels, corr_q25, corr_q75,
                        alpha=0.12, color=color)
        ax.plot(sigma_levels, corr_med, 'o-', color=color, lw=2, ms=5,
                label=f'{frac:.0%} corrupted')

        # Clean: dashed line, no markers, lighter IQR band
        ax.fill_between(sigma_levels, clean_q25, clean_q75,
                        alpha=0.07, color=color)
        ax.plot(sigma_levels, clean_med, '--', color=color, lw=1.5,
                alpha=0.8, label=f'{1-frac:.0%} clean')

    # Reference: identity line (median input displacement = ~sigma for corrupted)
    # The expected input displacement for corrupted points ≈ σ × √2 (2D Gaussian radius),
    # but just draw a light diagonal guide
    ax.plot(sigma_levels, sigma_levels, ':', color='gray', alpha=0.4, lw=1,
            label='y = σ (corruption scale)')

    ax.set_xlabel('Corruption σ (cm)')
    ax.set_ylabel('Output displacement median and IQR (cm)')
    ax.set_title('Correction of corrupted keypoints and collateral damage of clean keypoints')

    # Split legend into two columns: corrupted on left, clean on right
    ax.legend(fontsize=8, ncol=2, loc='upper left',
              columnspacing=1.0, handlelength=2.5)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_error_vs_sigma_by_frac_log(results, part_filter=None, save_path=None):
    """
    Same content as plot_error_vs_sigma_by_frac but with log-log axes.

    This may be clearer when sigma spans a wide range (e.g. 0.3–8 cm),
    since the clean-point lines can be orders of magnitude below the
    corrupted-point lines. Try both and keep whichever reads better.
    """

    x = results['all_input_disp']
    y = results['all_output_disp']
    is_corr = results['all_is_corrupted']
    fracs_arr = results['all_frac']
    sigmas_arr = results['all_sigma']

    mask = np.ones(len(x), dtype=bool)
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)

    frac_levels = sorted(results['frac_levels'])
    sigma_levels = sorted(results['sigma_levels'])

    palette = ['#4DBBD5', '#00A087', '#E64B35', '#3C5488', '#F39B7F', '#8491B4', '#B09C85']

    fig, ax = plt.subplots(figsize=(7, 5))

    for fi, frac in enumerate(frac_levels):
        color = palette[fi % len(palette)]

        corr_med, corr_q25, corr_q75 = [], [], []
        clean_med, clean_q25, clean_q75 = [], [], []

        for sigma in sigma_levels:
            cond = mask & (fracs_arr == frac) & (sigmas_arr == sigma)

            sel_c = cond & is_corr
            yc = y[sel_c]
            if len(yc) > 0:
                corr_med.append(np.median(yc))
                corr_q25.append(np.percentile(yc, 25))
                corr_q75.append(np.percentile(yc, 75))
            else:
                corr_med.append(np.nan); corr_q25.append(np.nan); corr_q75.append(np.nan)

            sel_cl = cond & ~is_corr
            ycl = y[sel_cl]
            if len(ycl) > 0:
                clean_med.append(np.median(ycl))
                clean_q25.append(np.percentile(ycl, 25))
                clean_q75.append(np.percentile(ycl, 75))
            else:
                clean_med.append(np.nan); clean_q25.append(np.nan); clean_q75.append(np.nan)

        corr_med = np.array(corr_med)
        corr_q25 = np.array(corr_q25)
        corr_q75 = np.array(corr_q75)
        clean_med = np.array(clean_med)
        clean_q25 = np.array(clean_q25)
        clean_q75 = np.array(clean_q75)

        ax.fill_between(sigma_levels, corr_q25, corr_q75,
                        alpha=0.12, color=color)
        ax.plot(sigma_levels, corr_med, 'o-', color=color, lw=2, ms=5,
                label=f'{frac:.0%} corrupted')

        ax.fill_between(sigma_levels, clean_q25, clean_q75,
                        alpha=0.07, color=color)
        ax.plot(sigma_levels, clean_med, '--', color=color, lw=1.5,
                alpha=0.8, label=f'{1-frac:.0%} clean')

    ax.plot(sigma_levels, sigma_levels, ':', color='gray', alpha=0.4, lw=1,
            label='y = σ (input scale)')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Corruption σ (cm)')
    ax.set_ylabel('Median output displacement (cm)')
    ax.set_title('Correction and collateral damage (log-log)')

    ax.legend(fontsize=8, ncol=2, loc='upper left',
              columnspacing=1.0, handlelength=2.5)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


# ── Generate new consolidated figures ───────────────────────────────────────

fig_path = os.path.join(FIGURE_ROOT, 'large_displacement_hexbin_pooled.pdf')
fig_new1 = plot_selective_correction_hexbin(displacement_results,
                                            part_filter=part_indices, save_path=fig_path)

fig_path = os.path.join(FIGURE_ROOT, 'large_displacement_compression_collateral.pdf')
fig_new2 = plot_compression_and_collateral(displacement_results,
                                            part_filter=part_indices, save_path=fig_path)

fig_path = os.path.join(FIGURE_ROOT, 'large_displacement_recovery_heatmap.pdf')
fig_new3 = plot_recovery_heatmap(displacement_results, threshold=0.2,
                                  part_filter=part_indices, save_path=fig_path)

fig_path = os.path.join(FIGURE_ROOT, 'large_displacement_error_vs_sigma.pdf')
fig_new4 = plot_error_vs_sigma_by_frac(displacement_results,
                                        part_filter=part_indices, save_path=fig_path)

fig_path = os.path.join(FIGURE_ROOT, 'large_displacement_error_vs_sigma_log.pdf')
fig_new5 = plot_error_vs_sigma_by_frac_log(displacement_results,
                                            part_filter=part_indices, save_path=fig_path)

fig_path = os.path.join(FIGURE_ROOT, 'large_displacement_median_heatmap.pdf')
fig_new6 = plot_displacement_heatmap(displacement_results,
                                      part_filter=part_indices, save_path=fig_path)

fig_path = os.path.join(FIGURE_ROOT, 'large_displacement_iqr_heatmap.pdf')
fig_new7 = plot_displacement_heatmap_with_iqr(displacement_results,
                                               part_filter=part_indices, save_path=fig_path)

fig_path = os.path.join(FIGURE_ROOT, 'large_displacement_split_heatmap.pdf')
fig_new8 = plot_split_heatmap(displacement_results,
                               part_filter=part_indices, save_path=fig_path)
