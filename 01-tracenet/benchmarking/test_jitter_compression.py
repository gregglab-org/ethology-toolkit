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

def apply_jitter(xy_clean, sigma_cm):
    """Add i.i.d. Gaussian noise to all keypoints. Units are cm."""
    noise = np.random.randn(*xy_clean.shape).astype(np.float32) * sigma_cm
    return xy_clean + noise, noise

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

def compute_displacements(xy_clean, xy_corrupted, xy_out):
    """
    Per-keypoint per-frame Euclidean distance from clean reference,
    for both the corrupted input and the model output.
    Trims clean/corrupted to match the shorter output.

    Returns:
        input_disp:  (out_frames, 14) in cm
        output_disp: (out_frames, 14) in cm
    """
    out_frames = xy_out.shape[0]
    total_frames = xy_clean.shape[0]
    trim = (total_frames - out_frames) // 2

    clean_trimmed = xy_clean[trim:trim + out_frames]
    corrupted_trimmed = xy_corrupted[trim:trim + out_frames]

    input_disp = np.linalg.norm(corrupted_trimmed - clean_trimmed, axis=-1)
    output_disp = np.linalg.norm(xy_out - clean_trimmed, axis=-1)

    return input_disp, output_disp

def compute_per_sigma_stats(results, part_filter=None):
    """Compute summary stats from the flat arrays, with optional part filtering."""
    x = results['all_input_disp']
    y = results['all_output_disp']
    sigmas = results['all_sigma']
    
    mask = np.ones(len(x), dtype=bool)
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)
    
    stats = []
    for sigma in results['sigma_levels']:
        sel = mask & (sigmas == sigma)
        xi, yi = x[sel], y[sel]
        ratios = yi / np.maximum(xi, 1e-10)
        stats.append({
            'sigma': sigma,
            'input_median': np.median(xi),
            'output_median': np.median(yi),
            'output_q25': np.percentile(yi, 25),
            'output_q75': np.percentile(yi, 75),
            'ratio_median': np.median(ratios),
            'ratio_q25': np.percentile(ratios, 25),
            'ratio_q75': np.percentile(ratios, 75),
        })
    return stats

def run_jitter_test(model, data_dict, arena_scales, sigma_levels, n_clips_per_sigma=100, nframes=24, device='cuda'):
    """
    Run the full jitter sweep. For each sigma level, sample clips,
    corrupt them, run the model, and collect displacement measurements.
    """

    all_input_disp = []
    all_output_disp = []
    all_sigma = []
    all_part_idx = []
    #per_sigma_stats = []

    for si, sigma in enumerate(sigma_levels):
        print(f"  σ = {sigma:.3f} cm  ({si+1}/{len(sigma_levels)})")

        clips_list = sample_scaled_data_clips(data_dict, arena_scales, nclips=n_clips_per_sigma, nframes=nframes)

        sigma_in = []
        sigma_out = []

        for ci in range(len(clips_list)):
            xy_clean = clips_list[ci]
            xy_corrupted, noise = apply_jitter(xy_clean, sigma)
            xy_out = run_pointnet_single(model, xy_corrupted, device=device)

            input_disp, output_disp = compute_displacements(xy_clean, xy_corrupted, xy_out)

            sigma_in.append(input_disp)
            sigma_out.append(output_disp)

            # Store flat with metadata
            n_pts = input_disp.size
            all_input_disp.append(input_disp.ravel())
            all_output_disp.append(output_disp.ravel())
            all_sigma.append(np.full(n_pts, sigma))
            part_idx = np.tile(np.arange(14), (input_disp.shape[0], 1))
            all_part_idx.append(part_idx.ravel())

        # # Summary stats
        # cat_in = np.concatenate([d.ravel() for d in sigma_in])
        # cat_out = np.concatenate([d.ravel() for d in sigma_out])
        # ratios = cat_out / np.maximum(cat_in, 1e-10)
        # 
        # stats = {
        #     'sigma': sigma,
        #     'input_median': np.median(cat_in),
        #     'output_median': np.median(cat_out),
        #     'output_q25': np.percentile(cat_out, 25),
        #     'output_q75': np.percentile(cat_out, 75),
        #     'ratio_median': np.median(ratios),
        #     'ratio_q25': np.percentile(ratios, 25),
        #     'ratio_q75': np.percentile(ratios, 75),
        # }
        # per_sigma_stats.append(stats)
        # print(f"    in: {stats['input_median']:.4f} cm,  out: {stats['output_median']:.4f} cm,  "
        #       f"ratio: {stats['ratio_median']:.3f}")

    results = {
        'sigma_levels': sigma_levels,
        'all_input_disp': np.concatenate(all_input_disp),
        'all_output_disp': np.concatenate(all_output_disp),
        'all_sigma': np.concatenate(all_sigma),
        'all_part_idx': np.concatenate(all_part_idx)
        #'per_sigma_stats': per_sigma_stats,
    }
    return results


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
    # The arena has a circular area with a readius of 17.5 centimeters
    center, radius = get_arena_circle(landmarks)
    arena_scales[key] = 17.5 / radius


# ── Run the test ────────────────────────────────────────────────────────────
# Jitter sigma levels in centimeters.
# For reference, a mouse body is roughly 3-4 cm nose-to-tail-base,
# so 0.5 cm is a substantial displacement.
JITTER_SIGMAS_CM = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2, 3])

jitter_results = run_jitter_test(
  model, data_dict, arena_scales, 
  sigma_levels=JITTER_SIGMAS_CM, 
  n_clips_per_sigma=1000, nframes=24
)


# ── Figures ─────────────────────────────────────────────────────────────────

def plot_compression_scatter(results, part_filter=None, save_path=None):
    """Hexbin density scatter: input displacement vs output displacement (cm)."""

    x = results['all_input_disp']
    y = results['all_output_disp']
    mask = (x > 1e-6) & (y > 1e-6)
    
    if part_filter is not None:
        mask = mask & np.isin(results['all_part_idx'], part_filter)
    
    
    x, y = x[mask], y[mask]

    fig, ax = plt.subplots(figsize=(6, 5.5))

    hb = ax.hexbin(x, y, xscale='log', yscale='log', gridsize=80,
                   cmap='inferno', mincnt=1, linewidths=0.1,
                   norm=mcolors.LogNorm())

    # Identity line
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]),
            max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, '--', color='white', alpha=0.7, lw=1.5, label='y = x (no correction)')
    ax.set_xlim(lims); ax.set_ylim(lims)

    # Running median
    log_x = np.log10(x)
    edges = np.linspace(np.percentile(log_x, 1), np.percentile(log_x, 99), 30)
    centers = (edges[:-1] + edges[1:]) / 2
    med, q25, q75 = [], [], []
    for i in range(len(edges) - 1):
        in_bin = (log_x >= edges[i]) & (log_x < edges[i+1])
        if in_bin.sum() > 10:
            med.append(np.median(y[in_bin]))
            q25.append(np.percentile(y[in_bin], 25))
            q75.append(np.percentile(y[in_bin], 75))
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
    ax.set_title('PointNet jitter compression')
    ax.legend(loc='upper left', fontsize=9)
    ax.set_aspect('equal')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_error_vs_sigma(stats, save_path=None):
    """Input and output error vs sigma. Shows the gap = correction magnitude."""

    sigmas = [s['sigma'] for s in stats]
    in_med = [s['input_median'] for s in stats]
    out_med = [s['output_median'] for s in stats]
    out_q25 = [s['output_q25'] for s in stats]
    out_q75 = [s['output_q75'] for s in stats]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sigmas, in_med, 's--', color='#E64B35', lw=1.5, ms=5,
            label='Input error (median)', alpha=0.7)
    ax.fill_between(sigmas, out_q25, out_q75, alpha=0.2, color='#3C5488')
    ax.plot(sigmas, out_med, 'o-', color='#3C5488', lw=2, ms=6,
            label='Output error (median ± IQR)')

    ax.set_xlabel('Jitter σ (cm)')
    ax.set_ylabel('Per-keypoint displacement (cm)')
    ax.set_title('Reconstruction error vs jitter intensity')
    ax.set_aspect('equal')
    ax.legend(fontsize=9)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_compression_ratio(stats, save_path=None):
    """Median compression ratio vs sigma with IQR band."""

    sigmas = [s['sigma'] for s in stats]
    med = [s['ratio_median'] for s in stats]
    q25 = [s['ratio_q25'] for s in stats]
    q75 = [s['ratio_q75'] for s in stats]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(sigmas, q25, q75, alpha=0.2, color='#4DBBD5')
    ax.plot(sigmas, med, 'o-', color='#4DBBD5', lw=2, ms=6)
    ax.axhline(1.0, ls='--', color='gray', alpha=0.5, label='No improvement')

    ax.set_xlabel('Jitter σ (cm)')
    ax.set_ylabel('Compression ratio\n(output error / input error)')
    ax.set_title('Jitter compression ratio')
    ax.legend(fontsize=9)
    ax.set_ylim(0, max(1.1, max(q75) * 1.1))
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_per_bodypart(results, save_path=None):
    """Compression scatter faceted by body-part group."""

    x_all = results['all_input_disp']
    y_all = results['all_output_disp']
    parts = results['all_part_idx']

    fig, axes = plt.subplots(1, len(PART_GROUPS), figsize=(4*len(PART_GROUPS), 4),
                             sharey=True, sharex=True)

    for ax, (name, indices) in zip(axes, PART_GROUPS.items()):
        mask = np.isin(parts, indices) & (x_all > 1e-6) & (y_all > 1e-6)
        x, y = x_all[mask], y_all[mask]

        if len(x) < 10:
            ax.text(0.5, 0.5, 'Insufficient data', transform=ax.transAxes, ha='center')
            continue

        ax.hexbin(x, y, xscale='log', yscale='log', gridsize=50,
                  cmap='inferno', mincnt=1, linewidths=0.1, norm=mcolors.LogNorm())

        lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]),
                max(ax.get_xlim()[1], ax.get_ylim()[1])]
        ax.plot(lims, lims, '--', color='white', alpha=0.7, lw=1)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_aspect('equal')

        ratio = np.median(y / np.maximum(x, 1e-10))
        ax.set_title(f'{name}\nratio: {ratio:.3f}', fontweight='bold')
        ax.set_xlabel('Input (cm)')

    axes[0].set_ylabel('Output displacement (cm)')
    fig.suptitle('Jitter compression by body part', fontweight='bold', y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


# ── Generate figures ────────────────────────────────────────────────────────
# figures will exclude the tail points in the statistics
part_indices = list(range(12))

per_sigma_stats = compute_per_sigma_stats(jitter_results, part_filter = part_indices)

fig_path = os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures/jitter_compression_scatter_alldata.pdf')
fig1 = plot_compression_scatter(jitter_results, part_filter = part_indices, save_path=fig_path)

fig_path = os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures/jitter_compression_line.pdf')
fig2 = plot_error_vs_sigma(per_sigma_stats, save_path=fig_path)

fig_path = os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures/jitter_compression_ratio_all_data.pdf')
fig3 = plot_compression_ratio(per_sigma_stats, save_path=fig_path)

