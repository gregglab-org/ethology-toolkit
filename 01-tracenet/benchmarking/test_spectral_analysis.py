"""
Spectral analysis test — compare high-frequency noise between PointNet and vision baselines.

Computes power spectral density (PSD) of keypoint trajectories for all trials
across the best-model tracking outputs (high-confidence vision vs. PointNet).
High-frequency spectral power is a proxy for tracking jitter/noise: vision
models with uncorrected jitter show elevated power at frequencies above the
physical movement bandwidth of a mouse.

Includes a paired permutation test comparing integrated band power (0.75–12.5 Hz)
between high-confidence vision and PointNet across all trials.

Produces three figures:
  1. histogram_of_total_power.pdf                  — histogram of per-trial band power
  2. PSD_high_conf_vs_pointnet_logscale.pdf        — mean PSD bar chart (log scale)
  3. spectrogram_pointnet.pdf                       — example spectrogram image
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import spectrogram


# ── paths ──────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

POINTNET_CODE_ROOT = os.path.join(REPO_ROOT, 'analysis/01-pointnet/code/new_pointnet_model')
FIGURE_OUTPUT_DIR  = os.path.join(REPO_ROOT, 'analysis/01-pointnet/figures')

BEST_POINTNET_RESULTS = '<BEST_POINTNET_RESULTS>'    # best-model pointnet tracking folder
BEST_VISION_RESULTS   = '<BEST_VISION_RESULTS>'      # best-model raw vision tracking folder
LANDMARK_LABELS_ROOT  = os.path.join(REPO_ROOT, 'analysis/00-vision/data/raw/labeled_dataset/landmark_labels')

sys.path.insert(0, POINTNET_CODE_ROOT)
from mouse_data_utils import (
    read_DLC_label_csv, trial_arena_from_name,
    get_arena_circle, load, read_trial_data, save,
)

EXPERIMENT_FOLDERS = ['24hr_fast', '72hr_fast', 'refed']

# Spectrogram parameters
FS        = 25.0      # sampling rate (Hz)
NPERSEG   = 128       # FFT window length
NOVERLAP  = 124       # overlap between windows

# Band-power integration limits for the permutation test
FMIN_BAND = 0.75
FMAX_BAND = 12.5

# Example trial for the representative spectrogram image
EXAMPLE_KEY = ('24hr_fast', 4, 1)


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


def interp_nans(x):
    """Linear interpolation over NaN gaps (needed before FFT)."""
    t = np.arange(len(x))
    good = np.isfinite(x)
    if good.sum() < 2:
        return np.zeros_like(x)
    return np.interp(t, t[good], x[good])


def compute_spectrogram(xy, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP):
    """
    Compute per-keypoint spectrogram, averaging x and y axes.

    Parameters
    ----------
    xy : ndarray, shape (T, npoints, 2)

    Returns
    -------
    f : 1-D frequency axis
    t : 1-D time axis
    S : ndarray, shape (npoints, len(f), len(t))
    """
    T, npoints, _ = xy.shape
    S_all = []

    for k in range(npoints):
        S_axes = []
        for d in range(2):
            x = interp_nans(xy[:, k, d])
            f, t, S = spectrogram(x, fs=fs, nperseg=nperseg, noverlap=noverlap,
                                  scaling='density', mode='psd')
            S_axes.append(S)
        S_all.append(0.5 * (S_axes[0] + S_axes[1]))

    return f, t, np.stack(S_all, axis=0)


def band_power(power, f, fmin=FMIN_BAND, fmax=FMAX_BAND):
    """Integrate PSD over a frequency band, averaged across keypoints."""
    power_avg = power.mean(axis=0)
    mask = (f >= fmin) & (f <= fmax)
    return np.trapz(power_avg[mask], x=f[mask])


def compute_spectral_results(pointnet_folder, vision_folder, landmark_labels):
    """
    Compute time-averaged PSD for each trial and each model.

    Returns
    -------
    spec_results : dict  {(exp,trial,arena): {model_name: power array}}
    f            : frequency axis
    """
    spec_results = {}
    f_out = None

    for exp in EXPERIMENT_FOLDERS:
        exp_pn  = os.path.join(pointnet_folder, exp)
        exp_vis = os.path.join(vision_folder, exp)

        pn_files   = os.listdir(exp_pn)
        vis_folders = os.listdir(exp_vis)

        for trial_name in pn_files:
            trial, arena = trial_arena_from_name(trial_name)
            key = (exp, trial, arena)
            landmarks = landmark_labels[key]
            _, radius = get_arena_circle(landmarks)
            scale = 17.5 / radius

            print(key)

            vis_folder = [d for d in vis_folders
                          if trial_arena_from_name(d) == (trial, arena)][0]
            vis_path = os.path.join(exp_vis, vis_folder)
            pn_path  = os.path.join(exp_pn, trial_name)

            cln_data = read_trial_data(vis_path, clean=True, conf_thresh=0.5)
            if cln_data is None:
                continue
            cleaned_xy = cln_data['xy']

            raw_data = read_trial_data(vis_path, clean=False)
            raw_xy     = raw_data['xy']
            confidence = raw_data['conf']

            high_conf_xy = raw_xy.copy()
            high_conf_xy[confidence < 0.5] = np.nan

            pointnet_xy = load(pn_path).astype(np.float32)

            # Remove tunnel frames (spurious detections corrupt the FFT)
            in_tunnel = np.isnan(pointnet_xy[:, 0, 0])
            high_conf_xy[in_tunnel] = np.nan
            raw_xy[in_tunnel]       = np.nan
            cleaned_xy[in_tunnel]   = np.nan

            f, t, spec_pn  = compute_spectrogram(pointnet_xy * scale)
            f, t, spec_hc  = compute_spectrogram(high_conf_xy * scale)
            f, t, spec_raw = compute_spectrogram(raw_xy * scale)
            f, t, spec_cl  = compute_spectrogram(cleaned_xy * scale)

            spec_results[key] = {
                'raw':       np.mean(spec_raw, axis=-1),
                'high_conf': np.mean(spec_hc,  axis=-1),
                'cleaned':   np.mean(spec_cl,  axis=-1),
                'pointnet':  np.mean(spec_pn,  axis=-1),
            }
            f_out = f

    return spec_results, f_out


def paired_permutation_test(spec_results, f, n_perm=100_000, seed=0):
    """
    Paired permutation test on integrated band power (high_conf vs. pointnet).

    Returns
    -------
    obs       : observed mean difference
    p_value   : one-sided permutation p-value
    hc_vals   : per-trial high_conf band powers
    pn_vals   : per-trial pointnet band powers
    """
    hc_vals, pn_vals = [], []
    for key, data in spec_results.items():
        hc_vals.append(band_power(data['high_conf'], f))
        pn_vals.append(band_power(data['pointnet'], f))

    d = np.array(hc_vals) - np.array(pn_vals)
    obs = np.mean(d)

    rng = np.random.default_rng(seed=seed)
    signs = rng.choice([-1, 1], size=(n_perm, len(d)))
    perm_stats = np.mean(d * signs, axis=-1)

    p = (np.sum(perm_stats >= obs) + 1) / (n_perm + 1)
    return obs, p, np.array(hc_vals), np.array(pn_vals)


# ── plotting ───────────────────────────────────────────────────────────────

def plot_band_power_histogram(hc_vals, pn_vals, save_path=None):
    """Overlapping histograms of per-trial integrated band power."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(pn_vals, bins=15, alpha=0.5, label='PointNet')
    ax.hist(hc_vals, bins=15, alpha=0.5, label='High confidence')
    ax.set_xlabel('Total power (0.75–12.5 Hz)')
    ax.set_ylabel('Trial count')
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.show()
    return fig


def plot_mean_psd(spec_results, f, bodypart_slice=slice(None, 12), save_path=None):
    """Side-by-side bar chart of mean PSD: high-confidence vs. PointNet (log scale)."""
    stacked = {}
    for method in ['high_conf', 'pointnet']:
        stacked[method] = np.stack([v[method] for v in spec_results.values()])

    x = f
    psd_hc = stacked['high_conf'][:, bodypart_slice, :].mean(axis=(0, 1))
    psd_pn = stacked['pointnet'][:, bodypart_slice, :].mean(axis=(0, 1))

    bar_w = np.diff(f)[0] * 0.8 / 2

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x, psd_hc, width=bar_w, label='High confidence', color='orange')
    ax.bar(x + bar_w, psd_pn, width=bar_w, label='PointNet', color='blue')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Mean power spectral density (cm²/Hz)')
    ax.set_yscale('log')
    ax.legend(frameon=True)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Saved: {save_path}')
    plt.show()
    return fig


def plot_example_spectrogram(spec_results, f, t_axis, key=EXAMPLE_KEY,
                             fstart=2000, fstop=2250, save_path=None):
    """
    Log-scale spectrogram image for one example trial (PointNet).

    NOTE: this function requires the *full* (non-time-averaged) spectrogram,
    so it recomputes for the example key.  The caller should provide the
    time axis from the full spectrogram.
    """
    # The full spectrogram is needed — recomputed inside main below.
    raise NotImplementedError('Called from main with pre-computed full spectrogram.')


# ── main ───────────────────────────────────────────────────────────────────

landmark_labels = load_landmark_labels(LANDMARK_LABELS_ROOT, EXPERIMENT_FOLDERS)

print('Computing spectrograms for all trials …')
spec_results, f = compute_spectral_results(
    BEST_POINTNET_RESULTS, BEST_VISION_RESULTS, landmark_labels,
)

# ── permutation test ───────────────────────────────────────────────────────
obs_diff, p_val, hc_vals, pn_vals = paired_permutation_test(spec_results, f)
print(f'Permutation test — observed mean Δ: {obs_diff:.4f}, p = {p_val:.6f}')

# ── figures ────────────────────────────────────────────────────────────────

fig1 = plot_band_power_histogram(
    hc_vals, pn_vals,
    save_path=os.path.join(FIGURE_OUTPUT_DIR, 'histogram_of_total_power.pdf'),
)

fig2 = plot_mean_psd(
    spec_results, f,
    save_path=os.path.join(FIGURE_OUTPUT_DIR, 'PSD_high_conf_vs_pointnet_logscale.pdf'),
)

# ── example spectrogram (requires full time-resolved spectrogram) ──────────
key = EXAMPLE_KEY
exp, trial, arena = key
landmarks = landmark_labels[key]
_, radius = get_arena_circle(landmarks)
scale = 17.5 / radius

vis_folder_root = os.path.join(BEST_VISION_RESULTS, exp)
vis_folders = os.listdir(vis_folder_root)
vis_folder = [d for d in vis_folders if trial_arena_from_name(d) == (trial, arena)][0]
vis_path = os.path.join(vis_folder_root, vis_folder)

pn_path = os.path.join(BEST_POINTNET_RESULTS, exp,
                        [fn for fn in os.listdir(os.path.join(BEST_POINTNET_RESULTS, exp))
                         if trial_arena_from_name(fn) == (trial, arena)][0])

pointnet_xy = load(pn_path).astype(np.float32)
raw_data    = read_trial_data(vis_path, clean=False)
raw_xy      = raw_data['xy']
confidence  = raw_data['conf']
high_conf_xy = raw_xy.copy()
high_conf_xy[confidence < 0.5] = np.nan
cln_data    = read_trial_data(vis_path, clean=True, conf_thresh=0.5)
cleaned_xy  = cln_data['xy']

in_tunnel = np.isnan(pointnet_xy[:, 0, 0])
for arr in [high_conf_xy, raw_xy, cleaned_xy]:
    arr[in_tunnel] = np.nan

f_full, t_full, spec_pn_full  = compute_spectrogram(pointnet_xy * scale)
f_full, t_full, spec_raw_full = compute_spectrogram(raw_xy * scale)
f_full, t_full, spec_hc_full  = compute_spectrogram(high_conf_xy * scale)
f_full, t_full, spec_cl_full  = compute_spectrogram(cleaned_xy * scale)

# Select a time window and average across body parts (first 12, excl. tail)
fstart, fstop = 2000, 2250
specs_all = [spec_raw_full, spec_hc_full, spec_cl_full, spec_pn_full]
log_specs = [np.log(s[:12, :, fstart:fstop].mean(axis=0) + 1e-10) for s in specs_all]

minval = min(np.min(s) for s in log_specs)
maxval = max(np.max(s) for s in log_specs)

fig3, ax3 = plt.subplots()
ax3.imshow(
    log_specs[3],   # PointNet
    origin='lower',
    aspect='auto',
    vmin=minval, vmax=maxval,
    extent=[t_full[fstart], t_full[fstop - 1], f_full[0], f_full[-1]],
)
ax3.set_xlabel('Time (s)')
ax3.set_ylabel('Frequency (Hz)')
ax3.set_title('PointNet')
plt.colorbar(ax3.images[0], ax=ax3, label='log PSD')
fig3.tight_layout()

spec_save = os.path.join(FIGURE_OUTPUT_DIR, 'spectrogram_pointnet.pdf')
fig3.savefig(spec_save, dpi=300, bbox_inches='tight')
print(f'Saved: {spec_save}')
plt.show()
