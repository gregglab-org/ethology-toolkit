# Data formats

This file describes every kind of data the code reads or writes, so the scripts can be adapted to new data. Shapes use NumPy order. The data and model weights are not in the repository. The stage READMEs for `00-vision`, `01-tracenet` and `03-micro_motifs` also have a "File formats" section for their own inputs and outputs.

## Experiment and identifiers

- **Assay:** a round arena (~35 cm across) with four sand pots (Pot 1–4) and a tunnel to the home cage. Each mouse runs two 30-minute phases, 4 hours apart: **Exploration** (seeds in Pot 2) and **Foraging** (seeds moved to Pot 4).
- **Metabolic states** (always in this order): `Fed`, `24hr fast`, `72hr fast`, `72hr fast + 12hr refeed`, `72hr fast + 1 week refeed`. Each mouse was tested in one state only. 94 mice, 188 sessions.
- **Batches vs states:** recordings are stored in experiment-batch folders (`24hr_fast/`, `72hr_fast/`, `refed/`; the lab also had `5xFAD/` videos used only for labeling). A batch contains several states (e.g. fed controls). **Always take the state from the metadata, not the folder name.**
- **Session key:** `(batch, trial, arena)` — one video per mouse per phase, named like `Trial     1 arena1` (note the run of spaces; parse with a regex such as `trial\s*(\d+)\s*arena\s*(\d+)`, case-insensitive).
- **Animal key:** numeric mouse IDs are reused across sexes and batches. A unique animal is `ID_Sex_State` (e.g. `41_Male_24hr fast`). Some older scripts instead add 100 to refed IDs and remap two female IDs (6 → 36, 2 → 26); the metadata file was later corrected for the latter.
- **Exclusions used in the paper:** `11_Male_72hr fast` and `3_Male_Fed` (mouse 3 never emerged during Exploration). Twelve sessions in which the mouse never left the home cage have no behavior data at all.
- **Frame rate:** ~25 frames/s (a 30-min session is ~45,000 frames; `FPS = 25` in `11-state_classification/code/config.py`). A 3-frame motif window is ~120 ms.

## Session metadata — `foraging_metadata_<batch>.csv`

One row per session.

| Column | Example | Notes |
|---|---|---|
| `Trial` | `Trial     1` | parse the number |
| `Arena` | `Arena 1` | parse the number |
| `Phase` | `Exploration` / `Foraging` | |
| `ID` | `41.0` | mouse number (reused across batches/sexes) |
| `Sex` | `Male` / `Female` | |
| `Latency to emerge` | `123.0` | seconds |
| `Fasting state` | `24hr fast` | the true metabolic state |

`reference_arena_landmarks.csv`: reference positions (cm, arena-centred) of `pot1`…`pot4` and `tunnel_center` (row 1 = x, row 2 = y).

## Video and labels (00-vision)

- **Video:** grayscale `.mp4`, one mouse/arena per file, ~512×384 or 400×300 px.
- **Keypoint labels:** per labeled video, a folder of PNG frames and `labels.csv`:
  ```
  filename,nose,nose,head_center,head_center,...,tail_tip,tail_tip
  ,x,y,x,y,...,x,y
  img2585.png,185.15,229.12,187.24,241.06,...
  ```
  Empty cells = point not labeled (occluded). Labels come in runs of ~5–30 consecutive frames.
- **Arena landmark labels:** DeepLabCut `CollectedData_<scorer>.csv`, one row per video: `pot1…pot4`, `circle1…circle3` (three points on the wall; the arena circle is fitted through them), `entrance_left`, `entrance_right` (tunnel).
- **Keypoints (14, in this order):** 0 nose, 1 head_center, 2 ear_left, 3 ear_right, 4 neck, 5 body_left, 6 body_middle, 7 body_right, 8 hip_left, 9 hip_middle, 10 hip_right, 11 tail_base, 12 tail_center, 13 tail_tip. Left/right pairs: (2,3), (5,7), (8,10). Midline: 0, 1, 4, 6, 9, 11, 12, 13.

## Keypoint tracks (00 → 01 → 03)

| File | Content |
|---|---|
| `xy_coordinates.pkl` (raw vision) | pickled `float16` array `(n_frames, 14, 2)`, pixel x, y; NaN = no detection |
| `confidence.pkl` (raw vision) | `float16` `(n_frames, 14)`, heatmap peak height, roughly 0–1 |
| `<video> coordinates.pkl` (TRACE-net) | `float16` `(n_frames, 14, 2)`, pixel x, y; whole frames NaN when the mouse is judged absent (e.g. in the tunnel) |

Load with `pickle.load`. Convert pixels to cm with the arena radius from the landmark labels.

## Motif labels (03 → 04, 08, 11)

- One pickle per session, `<batch>/Trial N arena M.pkl`.
- A `dict` `{k: int8 array (n_frames - 2,)}` with one array per fitted k (`03-micro_motifs/code/label_sessions.py`; originally `pose_clustering.py`); the paper uses `k = 21` (keys may be NumPy integers). The exploratory `original_code/cluster_inference.py` instead saved a single `int8` array `(n_frames,)`; it was not used for the paper.
- Values 0–20 = motif; **-1** = no label (mouse absent or a NaN keypoint in the window).
- **Alignment:** the arrays (the paper's labels, 3-frame windows) have length `n_frames - 2`: label `i` describes the window of frames `i, i+1, i+2`, i.e. centre frame `i + 1`. So label `i` lines up with tracking/zone row `i + 1`. With a window of W frames: length `n_frames - W + 1`, label `i` ↔ frame `i + (W - 1)/2`.
- Paper motif-n = label n.

## Per-frame zone occupancy (→ 04, 09, 11)

One CSV per session, `<batch>/Trial t arena a.csv`, one row per frame, 18 overlapping 0/1 columns:

`in_tunnel, in_tunnel_zone, in_pot1, in_pot1_zone, in_pot2, in_pot2_zone, in_pot3, in_pot3_zone, in_pot4, in_pot4_zone, in_sector1, in_sector2, in_sector3, in_sector4, in_tunnel_sector, in_center_zone, in_intermediate_zone, in_wall_zone`

Three schemes overlap: pot/tunnel flags (`in_X` = in the pot, `in_X_zone` = near it), a 5-way sector partition, and a 3-way radial partition (centre/intermediate/wall). The script that generated these from tracks + arena landmarks is not in this repo.

## Motif count tables (03 → 04)

`clustering_21.csv` — one row per mouse × phase × motif:
`Mouse ID, Phase, Sex, Fasting state, cluster ID, cluster counts` (`cluster ID = -1` counts unlabeled frames).

`clustering_21.csv` by location — the same plus `zone ID` (one of the 18 zone names), counts per zone.

## DeepFeats / module data (02 → 05, 07, 08, 11)

- **EthoVision exports (input):** Excel, one sheet per trial; metadata block on top, then per-frame columns renamed to `RecordTime, X, Y, Area, Areachange, Elongation, Velocity, inTunnel, inTunnelEntry, inTunnelZone, inArena, Pot1–Pot4, Sector1–Sector4, …, Center, Intermediate, Wall, Moving, NotMoving, Distance`.
- **DeepFeats `.Rdata` outputs:** `phenovectors` (excursion × 52 scaled features), `cluster_data` (cluster per excursion, train/test partition), `meta_data`, `centroids`, `ratioData` (reproducibility test), `temporal_data`.
- **`sequence_data.csv`** — one row per excursion:

  | Column | Example | Meaning |
  |---|---|---|
  | (row name) | `Mouse=1;Age=Adult;Phase=Exploration;State=Fed;Sex=Male;landmarkSet=1;coords=4940->4965;order=1;` | session fields and frame span |
  | `start`, `stop` | `4940`, `4965` | frame span, 1-indexed, inclusive |
  | `cluster` | `1`–`71` | DeepFeats cluster |
  | `modular` | `TRUE` | one of the 39 modules |
  | `partition` | `train` / `test` | DeepFeats train/test split |

  Mouse IDs here are the raw 1–61 numbers (no +100 refeed offset).
- **Per-mouse module counts** (`FFR_IndividualModuleExpression`): `MouseID` (`1_Fed_Male_Exploration`), `Module`, `Freq`, `mouse`, `state`, `sex`, `phase`.
- **Per-mouse location times** (`FFR_LocationFeatures.txt`): `Mouse, Age, Phase, State, Sex, HOME, NAP, TTP1–TTP4` (seconds at home, not at a pot, at pots 1–4).
- **39 module IDs:** 4, 5, 8, 10, 13, 15, 17, 18, 19, 20, 25, 26, 27, 28, 29, 31, 33, 36, 37, 40, 42, 43, 44, 47, 48, 49, 50, 52, 53, 56, 57, 59, 61, 62, 63, 66, 69, 70, 71. All other clusters are non-modular (nM).

## Per-frame merged table (→ 07, 09)

One CSV per session (e.g. `trial10_arena3_mouse17_Exploration_72hr fast + 12hr refeed.csv`; the lab's folder was `AllMetabolicStates_Dec25/`), one row per frame:

| Column(s) | Meaning |
|---|---|
| row index, `X` | frame index |
| 18 zone columns | as in zone occupancy above (0/1) |
| `cluster_labels` | motif 0–20, -1 = none |
| `Trial`, `Arena`, `Phase`, `Mouse.ID`, `Sex`, `Fasting.state` | session metadata |
| `module_labels` | DeepFeats cluster ID during an excursion, empty/NA between excursions |

Some R scripts also use position columns for plotting trajectories. The script that merged these streams is not in this repo; it aligns DeepFeats frame spans to the motif label arrays by frame number.

## Outcome table (→ 10)

`AllFFR_Combined_Distance_SandSeed.txt` — one row per mouse × phase: `MouseID, Sex, State, Phase, Distance` (cm), `FoodConsumed` (g; NA for 24-hr fasted), `Pot1–Pot4, TotalSand` (sand displaced, g), `mm_0 … mm_20` (motif frame counts), `Module_nM, Module_4 … Module_71` (excursion counts). Numbers may contain thousands separators.

## Per-session motif counts (08 → 12)

`motif_counts_per_session.csv` (from `08-transition_analysis/code/motif_counts_per_session.py`); the pseudotime analysis uses a filtered copy, `motif_counts_per_session_94mice.csv` (188 rows; excluded animals and never-emerged sessions removed). Columns: `animal_id, mouse_id, sex, metabolic_state, phase, age, latency_to_emerge, batch, trial, arena, emerged, n_frames, mm_-1, mm_0 … mm_20` (frame counts; `mm_-1` = unlabelled).

## Expression tables (11 → classifiers)

Long CSVs, one row per session × unit (× zone): `session_id, folder, trial, arena, metabolic_state, metabolic_order, phase, sex, mouse_id, mouse_uid, <unit>, [zone], frame_count, onset_count, total_valid_frames, [zone_valid_frames], occupancy_frac` (+ `modular` for modules). `<unit>` is `micro_motif` or `module`. `frame_count` = frames occupied; `onset_count` = number of entries.

## Transformer data (09)

- **Segment sequences** (`data/segment_sequences/<session>_segments.npy`): object array of dicts `{motif, location, duration, start_frame, end_frame}`, one per run of identical motifs.
- **Model folder** (`training_outputs/segment_model/`): `best_model.pt` (dict with `model_state`, `config`), `config.json` (vocab sizes, window = 64, d_model = 128, duration bins), `splits.json` (mouse-level train/val/test).
- **Classification windows** (`data/splits/{train,val,test}.npz`, key `data`): array of dicts with `X_motif`, `X_location`, `X_duration` (length-64 arrays) and `y_state`; `data/segment_windows/state_map.json` maps state names to integers. Built by a script not in this repo.

## Model weights

PyTorch checkpoints (`.pt`) store `model_state_dict` (vision, TRACE-net) or `model_state` (transformer). Not included.
