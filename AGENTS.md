# Notes for AI assistants

Read `README.md`, then the README of the folder you need, then `DATA_FORMATS.md`, then the code.

## Two kinds of folders

- **Toolkit stages** (`00-vision`, `01-tracenet`, `03-micro_motifs`): rewritten for reuse. Settings blocks, no machine-specific paths, data-specific choices in small files (below). With default settings they give the paper's results; each README says where they differ. `original_code/` in each holds the code as run for the paper, with its original README (method background, line-by-line settings, known issues). `01-tracenet/benchmarking/` holds the original TRACE-net tests for the paper.
- **Analysis stages** (`02`, `04`–`12`) and all `original_code/` and `benchmarking/` folders: **the code exactly as run for the paper**, kept unchanged so results stay traceable.
  - Run top to bottom or chunk by chunk (RStudio, with Python via `reticulate`, or IPython). Most have no `main()` and no command-line options; `09` takes paths relative to the working directory.
  - Paths are hard-coded: absolute Windows/macOS Dropbox paths, `setwd()` calls, or a `REPO_ROOT` built from `__file__` that assumes the lab's old layout (`analysis/<NN-name>/code/...`). Replace them; don't recreate the old folders.
  - Settings (phase, zone, batch, output names) are often edited in the body of a script between runs. Each README lists where.
  - Comments may use old names or mention files that are not here. Known bugs are documented in the READMEs, not fixed in the code. If you fix one in your copy, say so.

## Decide what you are doing

- **Reproducing a paper result:** look it up in `PAPER_MAP.md`. For toolkit stages use `code/` with default settings; for analysis stages set the paths and hand-edited settings listed in the README and run in the stated order. Random steps (k-means restarts, stability splits, permutations, network training) won't match exactly; compare conclusions (same motifs significant, same peak k, similar error).
- **Adapting to new data** (another animal, keypoint set, camera, frame rate or file layout): for the toolkit stages edit only the data-specific files below. A new animal, skeleton or camera needs newly trained models and refitted motifs (including choosing k); the lab's weights and centroids won't transfer. The analysis stages are worked examples to copy from: they need a long table of counts per animal × group × unit and the ID conventions in `DATA_FORMATS.md`.

## Where data-specific choices live (toolkit stages)

| File | Contents |
|---|---|
| `config.yaml` | Keypoint names and order, skeleton lines, optional `mirror_pairs`. Shared by all toolkit stages. |
| `00-vision/code/data_source.py` | Reading labels and frames (training); finding videos and landmarks, the position of an animal out of view, frame conversion (inference). |
| `00-vision/code/crop_settings.py` | Crop position and size, and network input size, for both vision models. Every input side must be a multiple of 8. |
| `00-vision/code/partition.py` | How labelled frames are grouped for the train/validation/test split (by video). |
| `01-tracenet/code/tracenet_settings.py` | TRACE-net keypoint roles (free points, spine), loss weights, rigid pairs, swap probabilities, Huber threshold in pixels, clip lengths in frames, emergence check. |
| `01-tracenet/code/tracenet_data.py` | Finding and reading raw tracks; output naming. |
| `03-micro_motifs/code/motif_settings.py` | Points left out of the motif features, mirror pairs, window length in frames. |
| `03-micro_motifs/code/motif_data.py` | Finding and reading corrected tracks; label file naming; session metadata for count tables. |

Each file's docstring states what it must return. Method files (datasets, architectures, augmentation, cleaning, features) need no changes for new data. Keep them close to the original so they stay comparable with it.

## Rules for the toolkit stages

1. **Adapt by editing the data-specific files**, keeping their output format. If new data can't fit that format, say so before changing method code.
2. **Settings** are the UPPER_CASE names at the top of each script. Change them with `--NAME value` on the command line, or in that block when running line by line. Don't write machine-specific paths into the code.
3. **Change settings files on disk, not in memory.** Data-loading worker processes re-read them, so changes made from another script don't reach the workers.
4. **Reason from the constraints, not our numbers.** Our values (crop sizes, pixel thresholds, frame counts) come from our cameras, mice and 25 frames/s. Each README explains the reasoning; use it to work out values for new data. Keep timescales in time, not frames, when the frame rate changes.
5. **Check each stage on your data:**
   - plot crops with keypoints on top;
   - check left/right after mirror flips;
   - check the animal's size in the network input;
   - compare with held-out hand labels after training;
   - draw tracks on video (`00-vision/code/make_tracking_video.py`);
   - look at example clips of each motif.
6. **Pilot before long runs:** a few hundred training steps (`MAX_STEPS` / `STEPS`), a few sessions (`ONLY_SESSIONS`), or a few k (`K_VALUES`), checking time and that the loss falls.
7. **Run `03-micro_motifs/code/check_motif_features.py`** after any change to the motif features or keypoint setup.
8. **Training and inference stay consistent on their own.** Vision models store their crop settings and keypoint names, and inference uses them. Weights go in each stage's `models/` folder, or give their paths.
9. **Scripts run top to bottom or in chunks**, with settings near the top and test lines commented out. Keep new code that way.

## Pitfalls that silently give wrong answers

Tracking and motifs:

- **Vision label order:** each video's labelled frames must be consecutive and in frame order. Otherwise the neighbouring-frame targets get weight 0.
- **Missing neighbouring frames:** the multi-frame vision input needs frames on each side of every labelled frame.
- **Wrong mirror pairs:** vision augmentation teaches the wrong side; motif features become handed (left and right turns become different motifs). Points not in a pair are treated as midline. Check `motif_settings.summary()`.
- **Animal size in the network input:** localizer about 15–25 px long; keypoint model at about the crop's native resolution.
- **TRACE-net free points and spine:** check them in `tracenet_settings.py` for any new skeleton.

Downstream data:

1. **State comes from metadata, not folder names.** Batch folders (`24hr_fast/`, `72hr_fast/`, `refed/`) each contain several states.
2. **Mouse IDs are not unique.** Use `ID_Sex_State`. Exclude `11_Male_72hr fast` and `3_Male_Fed` to match the paper.
3. **Frame alignment.** Motif label arrays are W − 1 frames shorter than the tracks: with W = 3, label `i` ↔ frame `i + 1`. DeepFeats `start`/`stop` are 1-indexed and inclusive.
4. **−1 means no motif.** Drop it before counting; it also breaks sequences.
5. **Motif renumbering.** A refit k-means gives the same clusters with different numbers. Match by centroid or label overlap before comparing with ours.
6. **Frame rate is ~25 frames/s.** Some comments say 125 ms per frame; that is wrong (40 ms).
7. **Other folders:** transition analyses use runs of identical motifs, not frames; modules may repeat (don't merge); odds ratios aren't collapsible (fit per animal); food consumed is missing for 24-hr fasted mice; `12-pseudotime` writes next to its code unless `FFR_DATA` and `FFR_OUT` are set.

## Names

- TRACE-net = `PointCorrectionNet` = "PointNet" in original code and file names.
- Motif = micro-motif = `mm` = `cluster ID` / `cluster_labels`, 0-based (motif-0 … motif-20), matching the paper.
- Module = DeepFeats cluster with `modular == TRUE` (39 of 71). Non-modular = `nM`.
- Older comments say "grammar", "syntax", "vocabulary", "dialect"; the paper calls these behavioural units, their order, and within-module motif composition.
