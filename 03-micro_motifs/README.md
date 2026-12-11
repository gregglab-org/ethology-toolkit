# 03-micro_motifs — sub-second motifs from invariant pose features

Each frame gets a motif label: a short movement pattern over a window of frames (ours: 3 frames, ~120 ms at 25 frames/s; 21 motifs). Input: corrected tracks from `01-tracenet`.

1. **Features** (`motif_features.py`): all pairwise distances among the points used in a window of frames, divided by the window's mean distance, then pooled so that mirror images give the same features. They don't depend on where the animal is, which way it faces, its size, or whether a pose is left- or right-handed.
2. **Standardise and PCA**, keeping ~95% of the variance (ours: 22 components).
3. **Choose k** (the number of motifs) by how reproducibly k-means splits the data.
4. **Final fit**: mini-batch k-means on all windows.
5. **Label** every window of every session; **count** motifs per session.

The code used for the paper and its notes are in `original_code/`.

## Quick start

```
python code/check_motif_features.py
python code/fit_features_pca.py --TRACKS_FOLDER path/to/tracenet --RESULTS_FOLDER path/to/motifs
python code/stability_test.py   --RESULTS_FOLDER path/to/motifs --K_VALUES 2-75
python code/fit_kmeans.py       --RESULTS_FOLDER path/to/motifs --K_VALUES 21
python code/label_sessions.py   --TRACKS_FOLDER path/to/tracenet --RESULTS_FOLDER path/to/motifs
python code/count_tables.py     --RESULTS_FOLDER path/to/motifs --METADATA_FOLDER path/to/metadata
```

`path/to/tracenet` is the output folder of `01-tracenet/code/tracenet_inference.py`. Each step reads the previous step's files from `RESULTS_FOLDER`.

## Settings and paths

- Each script starts with a block of UPPER_CASE settings; the values written there are defaults.
  - **Command line:** `--NAME value` replaces any of them.
  - **Line by line** (e.g. RStudio): edit the block.
- Data paths are empty and must be supplied.
- `CODE_FOLDER` is found from the script's location. Running line by line, set it to this `code/` folder.
- Points used, mirror pairs and window length are in `code/motif_settings.py`.

## Files

| File | Contents | Edit for new data? |
|---|---|---|
| `../config.yaml` | Keypoint names in order, optional `mirror_pairs` (shared by all stages) | **Yes**, for another keypoint set |
| `code/motif_settings.py` | Points left out, mirror pairs, window length | **Yes**, for another keypoint set or frame rate |
| `code/motif_data.py` | Finding and reading tracks, naming label files, session metadata | **Yes**, for another file layout or metadata |
| `code/motif_features.py` | The features (`orbit_pooled_features_windowed`) | No |
| `code/motif_clustering.py` | Stability scores, peak finding, final k-means fit | No |
| `code/fit_features_pca.py` | Step 1: features of all sessions, standardisation, PCA | Settings only |
| `code/stability_test.py` | Step 2: stability scores per k, peaks, plot | Settings only |
| `code/fit_kmeans.py` | Step 3: final model per k | Settings only |
| `code/label_sessions.py` | Step 4: labels per session | Settings only |
| `code/count_tables.py` | Step 5: motif counts per session, with metadata | Settings only |
| `code/motif_utils.py` | Command-line settings, saving files | No |
| `code/check_motif_features.py` | Tests of the features on synthetic poses, for any skeleton | No |
| `original_code/` | The original code as run for the paper (`pose_clustering.py` made the published motifs), unchanged, with its README | No |

---

## The features and mirror pairs

For each window of W frames (`WINDOW_FRAMES`) and the n points used, every distance between two of the W × n points is computed, within and across frames, and divided by the mean of these distances in the window.

**Mirror pooling.** A mirror image swaps every left point with its partner, in every frame; midline points (points not in a pair) stay put. Under that swap, each distance either:

- stays the same: between two midline points, or between a point and its own partner in the same frame;
- or trades places with exactly one other distance: left ear→nose with right ear→nose, left ear (frame 1)→right hip (frame 2) with right ear (frame 1)→left hip (frame 2), and so on.

Distances of the first kind are kept. Each trading pair is replaced by its **sum** and the **absolute value of its difference**. Both are unchanged by mirroring; the difference still records how asymmetric the pose is, but not which side. The number of features equals the number of distances, (W n)(W n − 1)/2: 630 for our 12 points and 3 frames.

**Set in `motif_settings.py`:**

- **Points used:** every keypoint in `config.yaml` except `EXCLUDED_POINTS` (ours: the two distal tail points, which move freely and are often unreliable).
- **Mirror pairs:** `mirror_pairs` in `config.yaml` (a list of `[left, right]` names) if given; otherwise every name containing `left` paired with the same name with `right`, as in the other stages.
  - Which point of a pair is listed first doesn't matter.
  - A pair must have both points used or both excluded; a point may be in only one pair.
  - All other points used are midline points.
  - Without any pairs, the features are the plain scaled distances.

**Tests** (`check_motif_features.py`, synthetic poses): for our skeleton and five made-up ones (11 points with pairs listed right-first and interleaved; no pairs; all paired; a single pair; a pair with an excluded midline point), at W = 1, 3 and 5, it checks:

- the number of features;
- features unchanged when poses are moved, turned, resized, mirrored, or only relabelled left↔right;
- agreement with an independent brute-force construction, from which both distances of every pooled pair are recovered (so only handedness is lost);
- features changed by things that are not symmetries (swapping a pair in some frames only, swapping one of several pairs, swapping a paired point with a midline point, reversing time);
- a missing point makes exactly the features that involve it missing;
- bad pairs are refused.


---

## Steps

**1. Features and PCA** (`fit_features_pca.py`)

- Sessions where the first point used (ours: the nose) is present in fewer than `MIN_PRESENT_FRAMES` (5,000) frames are skipped.
- Windows with any missing point are dropped.
- Features are standardised (zero mean, unit variance), then PCA on all windows.
- Components kept: as in the original, `keep_pcs` = the 0-based position of the last component with cumulative variance ≤ `VARIANCE_THRESHOLD` (0.95), and that many components are kept, i.e. one fewer than the number below the threshold. Ours: 22.
- **Memory:** all features are held at once (ours: ~7 million windows × 630, float32, ~18 GB, plus a standardised copy). Pilot with `ONLY_SESSIONS`.

**2. Stability** (`stability_test.py`)

- For each k, 64 times: two k-means fits (16 starts each) on separate random sets of 96,000 windows; both label a third set of 96,000; agreement is measured by the adjusted Rand index (ARI; 1 = identical, 0 = chance) and adjusted mutual information (AMI).
- **Peaks:** k where the mean ARI is higher than at both neighbouring k, ranked by how far it rises above the mean of the 5 values centred on it. Ours, scanning k = 2–75: k = 21 most prominent.
- Scores are added to `stability_scores_<W>frame.pkl` after every k, so the range can be covered in several runs.
- **Time:** ~8 s per fit at k = 21 on 2 CPU cores: ~20 min per k, about a day for k = 2–75. Pilot with `--K_VALUES 20,21 --N_REPEATS 2`.
- With little data, lower `N_SUB` and `N_PROBE` (3 × 96,000 windows are needed).

**3. Final fit** (`fit_kmeans.py`): for each k (`'peaks'`, or a list), 32 mini-batch k-means fits (seeds 0–31; 32 k-means++ starts each; batches of 128,000), keeping the lowest within-cluster sum of squares.

**4. Labels** (`label_sessions.py`): windows with any missing point get −1. Labels are saved for every k in the model file.

**5. Count tables** (`count_tables.py`): one row per session × motif, including −1. Sessions without metadata are left out and listed.

---

## File formats

The formats our default `motif_data.py` reads and the scripts write. For other layouts, change `motif_data.py` and keep what it returns.

### Inputs

**Corrected tracks** (`TRACKS_FOLDER`): the output of `01-tracenet/code/tracenet_inference.py`.

```
TRACKS_FOLDER/<experiment>/<video> coordinates.pkl     # frames x keypoints x 2, pixels, NaN = missing
```

- Read as `float32`. Keypoints in `config.yaml` order.
- File names must contain the trial and arena (`Trial     1 arena1 coordinates.pkl`); labels are named from them.
- Tracks from another source work if converted to this array.

**Metadata** (`METADATA_FOLDER`, count tables only): one CSV per experiment folder, `foraging_metadata_<experiment>.csv`, with columns `Trial` (e.g. `Trial     1`), `Arena` (`Arena 1`), `ID`, `Phase`, `Sex`, `Fasting state`; other columns are ignored. (The original script mapped experiment folders to differently named files, e.g. `foraging_metadata_24hr_fasted.csv`; the example data uses the folder names.)

### Outputs

In `RESULTS_FOLDER` (W = `WINDOW_FRAMES`):

| File | Content |
|---|---|
| `scale_and_pca_transforms_<W>frame.pkl` | dict: `scaler` (scikit-learn `StandardScaler`), `pca` (`PCA`, all components) |
| `pca_features_<W>frame.npy` | float32, windows × components kept: the reduced features of all windows |
| `features_info.json` | sessions used, windows, components kept, points, mirror pairs, settings |
| `stability_scores_<W>frame.pkl` | dict: `ari`, `ami`, each {k: list of 64 scores} |
| `stability_<W>frame.png` | ARI against k, peaks marked |
| `clustering_all_k.pkl` | dict {k: fitted `MiniBatchKMeans`}; its centres have as many columns as components kept |
| `cluster_labels/<experiment>/Trial <t> arena <a>.pkl` | dict {k: int8 array} |
| `cluster_count_dataframes/clustering_<k>.csv` | columns `Mouse ID, Phase, Sex, Fasting state, cluster ID, cluster counts` |

**Labels:** each array has n_frames − W + 1 entries. Label i describes frames i … i + W − 1 and belongs to frame i + (W − 1)/2 (ours: label i ↔ frame i + 1). Values 0 … k − 1; −1 = a missing point in the window. Labels from the paper ("motif-n" = label n) use k = 21.

---

## Adapting to new data

- **Keypoint set:** edit `config.yaml` (add `mirror_pairs` if names don't follow the left/right rule), then `EXCLUDED_POINTS` in `motif_settings.py`. Run `check_motif_features.py` (it ends with "All checks passed."); `motif_settings.summary()` lists the points used, pairs and midline points.
- **Which points to leave out:** ones that move freely relative to the body or are often missing (a window with any missing point gets no label).
- **No true mirror symmetry** (e.g. a side view): give `mirror_pairs: []` in `config.yaml`; features are then plain distances.
- **Frame rate:** set `WINDOW_FRAMES` (odd) to the frames in ~120 ms, or resample the tracks. Features grow quickly with W (W = 9 with our points: 5,778).
- **Resolution, arena or animal size:** nothing to change; features are scale-free.
- **Session length:** `MIN_PRESENT_FRAMES` counts frames (5,000 of ~45,000).
- **Refit rather than reuse:** our transforms and centres describe our mice in our arena. For new data run all steps, including the stability test; don't assume k = 21.
- **File layout or metadata:** edit `motif_data.py`.

---

## Relation to the paper's code

`original_code/pose_clustering.py` made the paper's motifs. With default settings, `code/` gives the same features, PCA, stability scores (for the same random subsets), final models and labels. Differences:

- The features work for any keypoint set and mirror pairs (`motif_settings.py`).
- The stability test draws its random subsets from `SEED`; the original was unseeded, so its scores vary slightly from run to run (the peaks should not).
- Example images and videos of motifs (Fig. 4C, S4, Movie S2) were made by the visualisation section of `original_code/pose_clustering.py`, which is out of date (see `original_code/README.md`).
