"""
Ground-truth accuracy test — compare PointNet vs. vision baselines on labeled frames.

Loads human-labeled keypoint coordinates and measures per-keypoint Euclidean
distance error (in cm) for four tracking pipelines:
  - raw vision output
  - high-confidence vision (low-conf points set to NaN)
  - cleaned vision (interpolated / gap-filled)
  - PointNet-corrected

Repeats the comparison across four training-data sizes (201, 508, 1007, 5008
labeled examples) and for train vs. validation partitions.

Produces two figures:
  1. dist_error_boxplots_all_models_log_no_tail.pdf  — grouped boxplots (log scale)
  2. barplots_mean_all_models_no_tail.pdf             — outlier-count barplots
"""

import os
import sys
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ── paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

# in interactive Rstudio session, you can define all these paths manually.
# Change REPO_ROOT to wherever your repo copy is located
# REPO_ROOT = 'C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar/'


POINTNET_CODE_ROOT = os.path.join(REPO_ROOT, 'analysis/01-pointnet/code/new_pointnet_model')
FIGURE_OUTPUT_DIR  = os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures')

LABELED_DATA_ROOT = os.path.join(REPO_ROOT, 'analysis/00-vision/data/raw/labeled_dataset')
# LABEL_BASE_FOLDER     = '<LABEL_BASE_FOLDER>'       # folder containing the labeled dataset
VISION_BASE_FOLDER    = '<VISION_BASE_FOLDER>'       # parent of inference_results/{size}/vision
POINTNET_BASE_FOLDER  = '<POINTNET_BASE_FOLDER>'     # parent of inference_results/{size}/pointnet
LANDMARK_LABELS_ROOT  = os.path.join(REPO_ROOT, 'analysis/00-vision/data/raw/labeled_dataset/landmark_labels')

sys.path.insert(0, POINTNET_CODE_ROOT)
from vision_dataset import MouseMultiFrameDataset as MouseData, partition_dataset
from mouse_data_utils import (
    read_DLC_label_csv, trial_arena_from_name,
    get_arena_circle, load, read_trial_data,
)


# ── data sizes to compare ─────────────────────────────────────────────────
DATA_SIZES = [(200, '201'), (500, '508'), (1000, '1007'), (5000, '5008')]
EXPERIMENT_FOLDERS = ['24hr_fast', '72hr_fast', 'refed']


# ── helpers ────────────────────────────────────────────────────────────────

def load_landmark_labels(landmark_root, experiment_folders):
    """Read arena landmark CSVs and return {(exp, trial, arena): DataFrame}."""
    landmark_labels = {}
    for exp in experiment_folders:
        landmark_folder = os.path.join(landmark_root, exp)
        csv_file = [f for f in os.listdir(landmark_folder) if '.csv' in f][0]
        csv_file = os.path.join(landmark_folder, csv_file)

        xcoords, ycoords, arena_names = read_DLC_label_csv(csv_file)
        trial_arena = [trial_arena_from_name(name) for name in arena_names]

        for i, (trial, arena) in enumerate(trial_arena):
            landmark_labels[(exp, trial, arena)] = pd.concat([
                xcoords.iloc[i], ycoords.iloc[i]
            ], axis=1).T

    return landmark_labels


def compute_arena_scales(landmark_labels, arena_radius_cm=17.5):
    """Return {key: scale_factor} converting pixels to cm."""
    scales = {}
    for key, landmarks in landmark_labels.items():
        _, radius = get_arena_circle(landmarks)
        scales[key] = arena_radius_cm / radius
    return scales


def compute_distance_errors(data_sizes, label_base, vision_base, pointnet_base,
                            landmark_labels, arena_scales):
    """
    For each training-data size, load vision + PointNet tracking and compute
    per-keypoint distance error (cm) against human labels.

    Returns
    -------
    all_errors : dict
        {data_size_str: {partition: {model_name: ndarray}}}
    """
    all_errors = {}

    for train_count, data_size in data_sizes:
        print(f'\n── data size {data_size} ──')

        data = MouseData(
            label_base,
            final_img_size=144,
            nframes_input=1,
            nframes_output=1,
            crop_type='keypoint',
        )

        train_prop = train_count / len(data)
        val_prop = 5000 / len(data)
        proportions = [train_prop, val_prop, 1 - (train_prop + val_prop)]

        train_dataset, val_dataset, test_dataset = partition_dataset(
            data,
            proportions=proportions,
            augment=(False, False, False),
            seed=0,
        )

        vision_tracking_folder  = os.path.join(vision_base, f'inference_results/{data_size}/vision')
        pointnet_results_folder = os.path.join(pointnet_base, f'inference_results/{data_size}/pointnet')

        all_errors[data_size] = {}
        loaded_tracking_data = {}

        for partition in ['train', 'val']:
            dataset_keys = (
                train_dataset.label_keys if partition == 'train'
                else test_dataset.label_keys + val_dataset.label_keys
            )

            raw_vision_list, cleaned_vision_list = [], []
            pointnet_list, confidence_list = [], []
            label_list, scales_list = [], []

            for key in dataset_keys:
                exp, trial, arena, frame_idx = key
                if exp == '5xFAD':
                    continue

                trial_key = (exp, trial, arena)

                if trial_key not in loaded_tracking_data:
                    # PointNet output
                    pn_exp = os.path.join(pointnet_results_folder, exp)
                    pn_file = [f for f in os.listdir(pn_exp)
                               if trial_arena_from_name(f) == (trial, arena)][0]
                    pn_xy = load(os.path.join(pn_exp, pn_file)).astype(np.float32)

                    # Vision output
                    vis_exp = os.path.join(vision_tracking_folder, exp)
                    vis_folder = [f for f in os.listdir(vis_exp)
                                  if trial_arena_from_name(f) == (trial, arena)][0]
                    vis_folder = os.path.join(vis_exp, vis_folder)

                    raw_data = read_trial_data(vis_folder, clean=False, conf_thresh=0.5)
                    cln_data = read_trial_data(vis_folder, clean=True,  conf_thresh=0.5)

                    loaded_tracking_data[trial_key] = {
                        'raw':      raw_data['xy'],
                        'cleaned':  cln_data['xy'],
                        'pointnet': pn_xy,
                        'conf':     raw_data['conf'],
                    }

                d = loaded_tracking_data[trial_key]

                raw_vision_list.append(d['raw'][frame_idx])
                cleaned_vision_list.append(d['cleaned'][frame_idx])
                pointnet_list.append(d['pointnet'][frame_idx])
                confidence_list.append(d['conf'][frame_idx])
                label_list.append(train_dataset.keypoint_labels[key]['coords'])

                _, radius = get_arena_circle(landmark_labels[trial_key])
                scales_list.append(radius)

            # Stack and compute distances
            raw_vision  = np.stack(raw_vision_list)
            cleaned     = np.stack(cleaned_vision_list)
            pointnet    = np.stack(pointnet_list)
            labels      = np.stack(label_list)
            confidence  = np.stack(confidence_list)
            scales      = 17.5 / np.array(scales_list)[:, None]

            high_conf = raw_vision.copy()
            high_conf[confidence < 0.5] = np.nan

            all_errors[data_size][partition] = {
                'pointnet':  np.linalg.norm(pointnet   - labels, axis=-1) * scales,
                'raw':       np.linalg.norm(raw_vision - labels, axis=-1) * scales,
                'high_conf': np.linalg.norm(high_conf  - labels, axis=-1) * scales,
                'cleaned':   np.linalg.norm(cleaned    - labels, axis=-1) * scales,
            }
            gc.collect()

    return all_errors


# ── plotting ───────────────────────────────────────────────────────────────

def plot_error_boxplots(all_errors, sizes, model_names, model_colors,
                        bodypart_slice=slice(None, 12), save_path=None):
    """Grouped boxplots of per-keypoint distance error (log scale)."""
    groups = []
    for size in sizes:
        group = []
        for model in model_names:
            d = all_errors[size]['val'][model][:, bodypart_slice]
            group.append(d[~np.isnan(d)])
        groups.append(group)

    group_gap = 2.8
    box_gap   = 0.32
    width     = 0.26
    n_models  = len(model_names)

    centers = group_gap * np.arange(len(groups))
    offsets = (np.arange(n_models) - (n_models - 1) / 2) * box_gap

    positions, data, colors = [], [], []
    for i, group in enumerate(groups):
        for j, d in enumerate(group):
            positions.append(centers[i] + offsets[j])
            data.append(d)
            colors.append(model_colors[j])

    flierprops = dict(marker='o', markersize=0.15, markerfacecolor='black',
                      markeredgecolor='black', linestyle='none')

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(data, positions=positions, widths=width,
                    patch_artist=True, flierprops=flierprops)

    for box, c in zip(bp['boxes'], colors):
        box.set_facecolor(c)
        box.set_alpha(0.35)
        box.set_edgecolor('black')
        box.set_linewidth(1.0)
    for med in bp['medians']:
        med.set_color('black')
        med.set_linewidth(1.5)

    ax.set_xticks(centers)
    ax.set_xticklabels(sizes)
    ax.set_ylabel('Distance error (cm)')
    ax.set_xlabel('Training data size')
    ax.set_yscale('log')

    handles = [Patch(facecolor=model_colors[i], edgecolor='black', alpha=0.35,
                     label=model_names[i]) for i in range(n_models)]
    ax.legend(handles=handles, title='Model')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.show()
    return fig


def plot_outlier_barplots(all_errors, sizes, model_names, model_colors,
                          bodypart_slice=slice(None, 12), save_path=None):
    """Barplots of outlier counts (points exceeding the 99.9th-percentile of raw vision)."""
    groups = []
    for size in sizes:
        group = []
        for model in model_names:
            d = all_errors[size]['val'][model][:, bodypart_slice]
            group.append(d[~np.isnan(d)])
        groups.append(group)

    group_gap = 1.75
    bar_gap   = 0.32
    bar_width = 0.26
    n_models  = len(model_names)

    centers = group_gap * np.arange(len(groups))
    offsets = (np.arange(n_models) - (n_models - 1) / 2) * bar_gap

    xs, heights, colors = [], [], []
    for i, group in enumerate(groups):
        raw = group[0]
        thresh = np.quantile(raw, 0.999)
        for j, data in enumerate(group):
            xs.append(centers[i] + offsets[j])
            heights.append(np.sum(data > thresh))
            colors.append(model_colors[j])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(xs, heights, width=bar_width, color=colors)

    ymax = max(heights) if heights else 1
    for x, h in zip(xs, heights):
        ax.text(x, h + 0.02 * ymax, f'{h:.0f}', ha='center', va='bottom', fontsize=6)

    ax.set_xticks(centers)
    ax.set_xticklabels(sizes)
    ax.set_xlabel('Training data size')
    ax.set_ylabel('Outlier count')
    ax.set_title('Outlier count by model (>99.9th percentile of raw vision)')

    handles = [Patch(facecolor=model_colors[i], edgecolor='black',
                     label=model_names[i]) for i in range(n_models)]
    ax.legend(handles=handles, title='Model')
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.show()
    return fig


# ── main ───────────────────────────────────────────────────────────────────

landmark_labels = load_landmark_labels(LANDMARK_LABELS_ROOT, EXPERIMENT_FOLDERS)
arena_scales    = compute_arena_scales(landmark_labels)

all_errors = compute_distance_errors(
    DATA_SIZES, LABEL_BASE_FOLDER, VISION_BASE_FOLDER, POINTNET_BASE_FOLDER,
    landmark_labels, arena_scales,
)

# ── generate figures ───────────────────────────────────────────────────────
sizes        = ['201', '508', '1007', '5008']
model_names  = ['raw', 'high_conf', 'cleaned', 'pointnet']
model_colors = ['red', 'orange', 'yellow', 'blue']

fig1 = plot_error_boxplots(
    all_errors, sizes, model_names, model_colors,
    save_path=os.path.join(FIGURE_OUTPUT_DIR, 'dist_error_boxplots_all_models_log_no_tail.pdf'),
)

fig2 = plot_outlier_barplots(
    all_errors, sizes, model_names, model_colors,
    save_path=os.path.join(FIGURE_OUTPUT_DIR, 'barplots_outlier_count_all_models_no_tail.pdf'),
)
