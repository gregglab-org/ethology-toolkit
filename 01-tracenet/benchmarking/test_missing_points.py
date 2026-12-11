"""
Missing-points test — compare NaN/missing keypoint rates across models and data sizes.

For each training-data size (201, 508, 1007, 5008), loads the full tracking
output (all trials, not just labeled frames) and counts how many keypoint
observations are missing (NaN) for each pipeline:
  - high-confidence vision (low-conf → NaN)
  - cleaned vision (gap-filled, but still some NaN)
  - PointNet-corrected

Uses the "best" PointNet model's output as the reference frame set: only
frames where the best model has valid data (after pruning extrapolated
endpoints) are counted.

Produces one figure:
  missing_points_by_model_size_trimmed.pdf — grouped barplot of % missing
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ── paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

POINTNET_CODE_ROOT = os.path.join(REPO_ROOT, 'analysis/01-pointnet/code/new_pointnet_model')
FIGURE_OUTPUT_DIR  = os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures')

INFERENCE_BASE           = '<INFERENCE_BASE>'            # parent of inference_results/{size}/...
BEST_POINTNET_RESULTS    = '<BEST_POINTNET_RESULTS>'     # best model pointnet tracking folder
BEST_VISION_RESULTS      = '<BEST_VISION_RESULTS>'       # best model raw vision tracking folder

sys.path.insert(0, POINTNET_CODE_ROOT)
from mouse_data_utils import load, trial_arena_from_name, read_trial_data


# ── data sizes to compare ─────────────────────────────────────────────────
DATA_SIZES = ['201', '508', '1007', '5008']

# Frames within this many frames of a fully-missing frame in the best model
# are excluded (removes extrapolated endpoints).
PRUNE_PAD = 64


# ── helpers ────────────────────────────────────────────────────────────────

def collect_trial_paths(pointnet_folder, vision_folder,
                        best_pointnet_folder, best_vision_folder):
    """
    Walk experiment subfolders and return aligned lists of paths for the four
    pipeline outputs (small-model vision, small-model pointnet, best-model
    pointnet, best-model vision).
    """
    all_vision, all_pointnet = [], []
    all_best_pn, all_best_vis = [], []

    for exp in os.listdir(pointnet_folder):
        exp_vis = os.path.join(vision_folder, exp)
        exp_pn  = os.path.join(pointnet_folder, exp)
        exp_bpn = os.path.join(best_pointnet_folder, exp)
        exp_bv  = os.path.join(best_vision_folder, exp)

        pn_trials = os.listdir(exp_pn)
        vis_all   = os.listdir(exp_vis)
        bpn_all   = os.listdir(exp_bpn)
        bv_all    = os.listdir(exp_bv)

        trial_arenas = [trial_arena_from_name(f) for f in pn_trials]

        for trial, arena in trial_arenas:
            match = lambda lst: [f for f in lst if trial_arena_from_name(f) == (trial, arena)]
            all_pointnet.append(os.path.join(exp_pn,  pn_trials[pn_trials.index(match(pn_trials)[0])]))
            all_vision.append(os.path.join(exp_vis,   match(vis_all)[0]))
            all_best_pn.append(os.path.join(exp_bpn,  match(bpn_all)[0]))
            all_best_vis.append(os.path.join(exp_bv,   match(bv_all)[0]))

    return all_vision, all_pointnet, all_best_pn, all_best_vis


def count_missing_points(vision_folders, pointnet_paths, best_pointnet_paths, pad=PRUNE_PAD):
    """
    Count total valid reference points and how many are missing for each model.

    Returns
    -------
    dict with keys: total, high_conf, cleaned, pointnet
    """
    total_pts       = 0
    missing_hc      = 0
    missing_cleaned = 0
    missing_pn      = 0

    for i in range(len(vision_folders)):
        best_pn_xy = load(best_pointnet_paths[i]).astype(np.float32)
        pn_xy      = load(pointnet_paths[i]).astype(np.float32)

        raw_data = read_trial_data(vision_folders[i], clean=False, conf_thresh=0.5)
        raw_xy   = raw_data['xy']
        conf     = raw_data['conf']

        high_conf_xy = raw_xy.copy()
        high_conf_xy[conf < 0.5] = np.nan

        cln_data   = read_trial_data(vision_folders[i], clean=True, conf_thresh=0.5)
        cleaned_xy = cln_data['xy']

        # Prune frames near fully-missing frames in the best model
        frames_missing = np.isnan(best_pn_xy[..., 0]).all(axis=1)
        extended = frames_missing.copy()
        for k in range(1, pad + 1):
            extended[k:]  |= frames_missing[:-k]
            extended[:-k] |= frames_missing[k:]

        best_pruned = best_pn_xy.copy()
        best_pruned[extended] = np.nan

        not_missing_best = ~np.isnan(best_pruned[..., 0])
        is_missing_hc    = np.isnan(high_conf_xy[..., 0])
        is_missing_cl    = np.isnan(cleaned_xy[..., 0])
        is_missing_pn    = np.isnan(pn_xy[..., 0])

        total_pts       += not_missing_best.sum()
        missing_hc      += (is_missing_hc & not_missing_best).sum()
        missing_cleaned += (is_missing_cl & not_missing_best).sum()
        missing_pn      += (is_missing_pn & not_missing_best).sum()

        print(f'  trial {i}')

    return {
        'total':     total_pts,
        'high_conf': missing_hc,
        'cleaned':   missing_cleaned,
        'pointnet':  missing_pn,
    }


# ── plotting ───────────────────────────────────────────────────────────────

def plot_missing_barplot(missing_totals, sizes, save_path=None):
    """Grouped barplot: percent missing keypoints by model and data size."""
    models = ['high_conf', 'cleaned', 'pointnet']
    colors = ['orange', 'yellow', 'blue']

    group_gap = 2.5
    within    = 0.4
    bar_width = 0.35

    centers = group_gap * np.arange(len(sizes))

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, size in enumerate(sizes):
        total  = missing_totals[size]['total']
        values = [missing_totals[size][m] / total * 100 for m in models]
        offsets = np.linspace(-within, within, len(models))

        for j, (val, offset) in enumerate(zip(values, offsets)):
            x = centers[i] + offset
            ax.bar(x, val, width=bar_width, color=colors[j])
            ax.text(x, val + 0.5, f'{val:.1f}', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(centers)
    ax.set_xticklabels(sizes)
    ax.set_ylabel('Percent missing (%)')
    ax.set_xlabel('Training data size')

    handles = [Patch(facecolor=colors[i], edgecolor='black', label=models[i])
               for i in range(len(models))]
    ax.legend(handles=handles, title='Model')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.show()
    return fig


# ── main ───────────────────────────────────────────────────────────────────

missing_totals = {}

for data_size in DATA_SIZES:
    print(f'\n── data size {data_size} ──')

    vision_folder   = os.path.join(INFERENCE_BASE, f'inference_results/{data_size}/vision')
    pointnet_folder = os.path.join(INFERENCE_BASE, f'inference_results/{data_size}/pointnet')

    vis_paths, pn_paths, best_pn_paths, _ = collect_trial_paths(
        pointnet_folder, vision_folder,
        BEST_POINTNET_RESULTS, BEST_VISION_RESULTS,
    )

    missing_totals[data_size] = count_missing_points(vis_paths, pn_paths, best_pn_paths)

# ── generate figure ────────────────────────────────────────────────────────

fig = plot_missing_barplot(
    missing_totals, DATA_SIZES,
    save_path=os.path.join(FIGURE_OUTPUT_DIR, 'missing_points_by_model_size_trimmed.pdf'),
)
