# EthoTools — code for "An ethology toolkit reveals fasting and recovery reorganize behavioral units of naturalistic foraging across timescales in mice"

Gregg Lab, University of Utah. *(Authors and citation to be added.)*

The analysis code behind the paper, from video to statistics. The folders are of two kinds:

- **Toolkit stages** (`00-vision`, `01-tracenet`, `03-micro_motifs`): rewritten to be adapted to new data (other animals, keypoint sets, cameras, file layouts). With default settings they give the published results. The code as run for the paper is kept beside it in `original_code/`.
- **Analysis stages** (`02`, `04`–`12`): the code exactly as run for the paper. They are a record of how each result was made, not a package: many scripts have hard-coded paths from the lab's machines and settings edited by hand between runs. Each README gives the order to run, the data formats, and what to edit.

Data and model weights are not in the repository.

## License

This repository is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). It permits academic, nonprofit, and personal research use. Commercial use requires a separate commercial license from the repository owner.

## The pipeline

```
 overhead video (25 fps)                     EthoVision centre-point tracking
        │                                                │
 00-vision        14 keypoints / frame                   │
        │                                                │
 01-tracenet      corrected keypoints (TRACE-net)        │
        │                                                │
 03-micro_motifs  21 motifs (~120 ms)          02-deepfeats_modules  excursions → 39 modules
        │                                                │
        ├──────────── per-frame table: motif + module + zone + metadata ───────────┤
        │
 04  motif regulation by state (GLMMs, zones, recovery classes)
 05  module regulation by state (GLMs) + arena occupancy
 07  motif composition within modules ("dialects")
 08  transition order: non-randomness + state-dependent rules
 10  motif/module counts vs distance and food eaten
 11  per-session expression tables + metabolic-state classifiers (logistic regression)
 12  pseudotime: each mouse on a fasted-to-fed axis; gatekeeper motifs
 09  SegmentTransformer: pre-training + state classification
```

## Folders

| Folder | What it does | Kind | Language |
|---|---|---|---|
| [`00-vision`](00-vision/) | Keypoints from video: a two-stage network (find the animal, then place each keypoint). Training, inference, videos with the tracking drawn on. | toolkit | Python |
| [`01-tracenet`](01-tracenet/) | TRACE-net: corrects vision tracks (identity swaps, mirror-image bodies, jumps, jitter, gaps) from coordinates alone. Heuristic cleaning, training, inference; the paper's benchmark tests in `benchmarking/`. | toolkit | Python |
| [`02-deepfeats_modules`](02-deepfeats_modules/) | DeepFeats: excursion segmentation, phenovectors, clustering into modules | as run (toolkit + prep) | R |
| [`03-micro_motifs`](03-micro_motifs/) | Motifs: pose features independent of position, orientation, size and handedness over 3 frames, clustered with stability-chosen k-means; a label per frame and counts per session | toolkit | Python |
| [`04-micro_motif_metabolic_regulation`](04-micro_motif_metabolic_regulation/) | State effects on motif use, overall and by zone; recovery classes | as run | R |
| [`05-module_metabolic_regulation`](05-module_metabolic_regulation/) | State effects on module use; time at arena locations | as run | R |
| [`07-syntax_and_dialect`](07-syntax_and_dialect/) | State effects on motif composition within modules; upset plots | as run | R |
| [`08-transition_analysis`](08-transition_analysis/) | Non-random ordering; usage-independent transition rules (per-mouse log-linear model) | as run (method + stats) | Python |
| [`09-transformer`](09-transformer/) | SegmentTransformer pre-training, fine-tuning, baselines, graph analysis | as run | Python |
| [`10-outcome-regression`](10-outcome-regression/) | Negative-binomial models linking unit counts to distance and food consumed | as run | R |
| [`11-state_classification`](11-state_classification/) | Per-session expression tables; metabolic-state classifiers from motif and module expression | as run | Python, R |
| [`12-pseudotime`](12-pseudotime/) | Diffusion-pseudotime axis from motif profiles; gatekeeper motifs; permutation tests | as run | Python |

Repository-wide files:

- [`AGENTS.md`](AGENTS.md): notes for AI assistants: reproducing vs adapting, where setup-specific choices live, pitfalls.
- [`DATA_FORMATS.md`](DATA_FORMATS.md): every data file the code reads or writes, with columns, shapes and ID conventions.
- [`PAPER_MAP.md`](PAPER_MAP.md): figure panel → script.
- [`config.yaml`](config.yaml): the keypoint set (names in order, skeleton lines, optional mirror pairs), shared by the toolkit stages; same format as the lab's labelling app.
- [`environment/`](environment/): Python and R packages.

## How the toolkit stages are organised

- **Data-specific choices** are kept in a few small files, separate from the method code. Adapting to new data means editing those:

  | File | What it covers |
  |---|---|
  | `config.yaml` | keypoints and mirror pairs |
  | `00-vision/code/data_source.py` | file layout |
  | `00-vision/code/crop_settings.py` | camera and arena |
  | `01-tracenet/code/tracenet_settings.py` | keypoint roles, sizes and frame counts |
  | `01-tracenet/code/tracenet_data.py` | file layout |
  | `03-micro_motifs/code/motif_settings.py` | points used, mirror pairs, window length |
  | `03-micro_motifs/code/motif_data.py` | file layout, session metadata |

- **Scripts** run from the command line or chunk by chunk (e.g. RStudio with `reticulate`). Each starts with a block of UPPER_CASE settings; `--NAME value` on the command line replaces any of them. Paths are left empty and must be supplied.

## Where to start

- **Track keypoints in your own videos:** `00-vision` → `01-tracenet`. TRACE-net needs only coordinate arrays and confidences, so it can follow any keypoint tracker.
- **Find motifs in your own pose data:** `03-micro_motifs`.
- **Segment excursions from a home base:** `02-deepfeats_modules`.
- **Test whether a manipulation changes behavioral order, not just frequency:** `08-transition_analysis/code/transition_rules_motifs_and_modules.py`.
- **Classify internal state from short behavior windows:** `09-transformer`.
- **Reproduce a figure:** look it up in `PAPER_MAP.md`.

## Terminology

| Paper | Code |
|---|---|
| TRACE-net / TRACEnet | `PointCorrectionNet`; `pointnet_*` and "PointNet" in original code |
| motif (motif-0 … motif-20) | micro-motif, `mm_<n>`, `cluster ID`, `cluster_labels` (same 0-based numbers) |
| module (mod-#), non-modular (nM) | `Module_<n>`, `module_labels`, DeepFeats `cluster` with `modular == TRUE` |
| metabolic state | `Fasting state` / `Fasting.state` / `state`: `Fed`, `24hr fast`, `72hr fast`, `72hr fast + 12hr refeed`, `72hr fast + 1 week refeed` |
| Exploration / Foraging phase | `Phase` |
| zone / location | `in_pot1_zone`, `in_tunnel_zone`, … ; Noldus `Pot1`, `TTP1`, `HOME`, `NAP` |

Older comments use "grammar", "syntax" and "vocabulary" for what the paper calls the behavioral units and their order.
