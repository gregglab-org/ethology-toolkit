> **About this folder.** The lab's original motif code, exactly as run for the paper (`pose_clustering.py` made the published motifs), with its original README below (unchanged). The current code is in `../code/` (see `../README.md`, "Differences from the original code").
> Paths in the README below refer to the original layout: `code/` is this folder; `mouse_data_utils` is in `../../01-tracenet/original_code/`.

# 03-micro_motifs — sub-second motifs from invariant pose features

**Paper:** Results "Identification of Primitive Foraging Motifs", Fig. 4A–C, Fig. S4, Movie S2; Methods "Motif definitions".
**Language:** Python (NumPy, scikit-learn).
**Input:** corrected tracks from `01-tracenet`. **Output:** a motif label per frame, used by `04`, `08`, `11`, `12`.

---

## How it works

Each frame gets one of **21 motifs**, a short movement pattern over 3 frames (~120 ms at 25 frames/s).

1. **Window.** For each frame, take it and its two neighbours. Drop the two distal tail points (tail centre and tip move freely and are often unreliable), leaving 12 points × 3 frames = 36 points.
2. **Distances.** Compute all 630 pairwise distances among the 36 points, within and across frames. Distances don't depend on where the animal is or which way it faces.
3. **Scale.** Divide every distance by the **mean** of the window's 630 distances, so body size and camera zoom drop out. (The docstring says "median"; the code uses the mean.)
4. **Mirror invariance ("orbit pooling").** A mirror image swaps every left point with its right partner. Under that swap each distance either stays itself or trades places with exactly one partner distance. Each such pair is replaced by its **sum** and the **absolute value of its difference**: both are unchanged by mirroring, and the difference still records how lopsided the pose is, just not which side. Distances unchanged by the swap are kept as they are. The result is still 630 numbers; only handedness is lost, so a left turn and a right turn are the same motif.
5. **Standardise and reduce.** Standardise each feature (zero mean, unit variance) so long distances don't dominate, then PCA. Keep 22 components (~95% of variance).
6. **Choose the number of motifs (k) by stability.** For each candidate k:
   - draw three non-overlapping random sets of 96,000 windows;
   - fit k-means (k-means++ start, best of 16) to the first two sets separately;
   - label the third set with both models and measure agreement with the adjusted Rand index (1 = identical labelling, 0 = chance);
   - repeat 64 times.

   Local peaks in mean agreement are ranked by how far they rise above the mean of the 5 surrounding values. The most prominent peak was **k = 21**.
7. **Final model.** Mini-batch k-means on all ~7 million windows (batch 128,000; k-means++ with 32 starts), keeping the lowest within-cluster sum of squares.
8. **Label every frame** with its nearest centroid. Windows with any missing point get **-1**.

---

## Files

| File | What it does | Status |
|---|---|---|
| `code/pose_clustering.py` | **The exact record of how the published motifs were made.** In order: feature function (`orbit_pooled_features_windowed`, `W = 3`); features for every session with ≥ 5,000 valid frames; scaler + PCA fit (saved as `scale_and_pca_transforms_3frame.pkl`); 95% variance cut; stability test (agreement scores per k, saved as `ARI_scores_96k_3frames.pkl`); peak finding; final mini-batch k-means for every peak k (`clustering_all_k.pkl`, a dict k → model); per-frame labels for every session (a dict k → int8 array per session); per-mouse count tables per k (`cluster_count_dataframes/clustering_<k>.csv`); then UMAP and pose-visualisation sections. | Needs a lot of RAM (the full 7M × 630 feature matrix). Run top to bottom, chunk by chunk. See "Known issues". |
| `code/streaming_pca.py` | Memory-efficient rewrite of the feature + PCA step: two passes with running mean and covariance (~1–2 GB RAM). Saves its own transform format (`streaming_pca_transforms_<W>frame.pkl`), the reduced features, and per-file boundaries. | Set to `WINDOW_SIZE = 9` (longer-window exploration). Use `3` for the paper's setting. |
| `code/cluster_stability.py` | Stand-alone stability test on `streaming_pca.py` output: same design (`K_RANGE = 2..50`, `N_SUB`/`N_PROBE` = 96,000, 64 repeats, 16 starts), plus boxplot, mean-agreement line with peaks, and heatmap. | The paper scanned k = 2–75. |
| `code/fit_kmeans.py` | Stand-alone final fit: many mini-batch runs, then full k-means refinement of the best few. | `K = 25`, `WINDOW_SIZE = 9` are placeholders from exploration. This two-stage fit refines, rather than repeats, the paper's procedure, so labels may differ slightly. |
| `code/cluster_inference.py` | Stand-alone labelling of every tracking file with a streaming transform + fitted model. One int8 array per session, **padded to full length** (-1 at both ends), saved as `trial <t> arena <a>.pkl`. | Reads the streaming transform format, not `pose_clustering.py`'s scikit-learn objects. |

For new datasets the stand-alone route (`streaming_pca.py` → `cluster_stability.py` → `fit_kmeans.py` → `cluster_inference.py`) is cleaner and fits in memory. For reproduction use `pose_clustering.py`.

All scripts import `mouse_data_utils` from `../../01-tracenet/code/` and use either a `REPO_ROOT` with the lab's old folder layout or hard-coded Windows paths: set the path block first.

---

## Data formats

**Input:** corrected tracks, one pickle per session, float `(n_frames, 14, 2)`, NaN where missing. Keypoint order as in `00-vision/README.md`.

**Feature matrix:** `(n_windows, 630)` for 12 points × 3 frames. In general, N points × W frames gives (N·W)(N·W − 1)/2 features.

**Label files (paper version, from `pose_clustering.py`):**
- one pickle per session, `<batch>/Trial N arena M.pkl`;
- each holds a dict `{k: int8 array}`, one array per fitted k; the paper uses `k = 21` (keys are NumPy integers, so match with `int(k) == 21`);
- each array has **`n_frames − 2`** entries: label `i` describes frames `i, i+1, i+2`, so it belongs to **frame `i + 1`** of the tracks and zone tables;
- values 0–20; **-1** = no label (a missing point in the window). Paper "motif-n" = label n.

**Count tables:** `clustering_21.csv`, one row per mouse × phase × motif; columns `Mouse ID, Phase, Sex, Fasting state, cluster ID, cluster counts` (cluster ID -1 counts unlabelled frames). Metadata are joined from `foraging_metadata_<batch>.csv` by (trial, arena). Sessions with no metadata row or missing metadata are skipped; they are listed in comments at the end of that section.

**Count tables by zone** (same columns plus `zone ID`) were made by crossing labels with per-frame zone-occupancy files. That script is not in this repo; the alignment rule is label `i` ↔ zone row `i + 1`.

---

## Reproducing the published motifs

1. Point `tracking_base_folder` (several places in `pose_clustering.py`) at the corrected tracks and `save_folder` at an output folder.
2. Run the feature + PCA section. Expect ~7 million windows.
3. Stability: the loop runs one block of k at a time (currently `k_list = np.arange(41, 50)`) and adds results to a saved dict. Run blocks covering 2–75. The random generator is **unseeded** (`np.random.default_rng()`; the `random_seed = 131` line above it is unused), so agreement values vary slightly between runs; the peak at 21 should not.
4. Fit the final models, label all sessions, build count tables.
5. **Check:** with our saved scaler, PCA and k-means, labels should match the paper's saved labels exactly. A refit from scratch gives the same partition up to **renumbering**: match new clusters to ours by centroid distance or label overlap before comparing.

---

## Adapting to new data

### Same skeleton, different videos

- **Resolution, arena size, animal size:** no change; features are scale-free.
- **Frame rate:** the window is 3 frames. To keep ~120 ms at another rate, either resample tracks to 25 frames/s or set `W` (odd) to the number of frames in ~120 ms. Longer windows give longer, more temporal motifs and many more features (W = 9 → 5,778).
- **Refit or apply?** Our scaler, PCA and centroids describe *our* mice in *our* arena. For new data, refit the whole procedure unless you specifically want to place new animals into our motif space. If you apply our model, first check that the new features look like ours (e.g. PCA variance explained, distance to nearest centroid).
- **Number of motifs:** re-run the stability test; don't assume 21.

### Different animal or keypoint set

Edit the feature function (copies in `pose_clustering.py`, `streaming_pca.py`, `cluster_inference.py`; keep them identical):

| Item | Current value | Change to |
|---|---|---|
| Point count check (`assert N == 14`) and index names | 14 named points | your points |
| Points used (`N = 12`, drop the last two) | tail centre and tip excluded | the points you trust; free-moving or unreliable parts are best left out, and they must be the last in the order or the slicing must change |
| Left/right pairs (`LR_types`) | ears, body sides, hips | your mirror pairs |
| Midline points (`MID_types`) | nose, head centre, neck, body middle, hip middle, tail base | your unpaired points |
| Scale | mean pairwise distance in the window | keep, or a stable body length if your skeleton's spacing is very uneven |

Without true left/right pairs (e.g. a side view), drop orbit pooling and keep plain distances. The method needs only distances among points across a few frames.

---

## Known issues

- The UMAP and pose-visualisation sections at the end of `pose_clustering.py` are stale: the last one uses an older single-frame feature function, 12 PCA components, and `clustering.pkl` / `scale_and_pca_transforms.pkl` from an earlier model. Rewrite with `orbit_pooled_features_windowed`, the 22 PCs and the k = 21 model before making example images.
- The stability loop is edited by hand between runs (`k_list`), and its seed is not fixed.
- The paper version saves labels 2 frames shorter than the tracks; `cluster_inference.py` pads to full length. Don't mix them without accounting for the offset.
- Paths are hard-coded throughout.
