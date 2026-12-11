# reticulate::use_condaenv(condaenv = 'shmoseq', required = T)
"""
09c_module_expression_table.py — module modeling tables from DeepFeats sequences.

Builds the module-level analogs of the hidden-state tables written by 09, using
the coworker's per-sequence DeepFeats export `data/sequence_data.csv`. Each row
of that file is ONE behavioral sequence (a cluster instance) in one session,
with the raw video frame span [start, stop] and its `cluster` label. This gives
us what the earlier RData counts could not: true FRAME occupancy per module and
a frame-by-frame intersection with arena zone occupancy.

Outputs (in results/.../exported_state_sequences/, alongside the other tables):
  * module_expression_long.csv       — one row per (session x module):
        frame_count (sum of sequence durations), onset_count (# sequences),
        total_valid_frames (all sequence frames in the session), occupancy_frac,
        + metabolic/phase/sex/mouse fields. REGENERATED from sequence_data;
        onset_count is identical to the RData Freq (verified), frame_count is new.
  * module_zone_expression_long.csv  — one row per (session x module x zone),
        SAME format plus `zone` and `zone_valid_frames`. Zones OVERLAP (a frame
        can be inside several), so each zone is tallied independently.

Key facts baked in (see DECISIONS_LOG and the session sanity checks):
  * "module" vs "cluster": sequence_data has ALL 71 clusters, every one marked
    modular=TRUE (the modularity test was run downstream, outside DeepFeats).
    EVERY cluster is expressed as its own category here -- nothing is collapsed
    into `nM`. The downstream test flagged 39 of the 71 as real modules; that set
    is carried in a boolean `modular` column so the module-only view is a filter
    (modular==True), not a lossy relabel. (For the modular labels, onset_count
    still equals the original RData Freq exactly.)
  * Session join: (raw State, Sex, Phase, Mouse) parsed from the `rownames`
    string. Mouse ids here are the true DeepFeats ids (1-61, no +100 refeed
    offset), so they match the metadata ID column directly after the 2->26 /
    6->36 metadata typo fix. All 188 sessions match; all have a zone file.
  * Frame indexing: start/stop are 1-indexed R frame numbers; zone occupancy is
    a 0-indexed Python array. R frame f -> zone row f-1. Verified max(stop) never
    exceeds a session's zone length, so no sequence runs off the end. (The
    `coords=...` field in rownames is bugged and is NOT used — only start/stop.)
    Sequences are defined on raw frames, so — unlike the 3-frame micro-motif
    window in 09 — there is NO center-alignment offset here.

Run AFTER the metadata typo fix. Needs only pandas/numpy + config for paths.
"""
import os, sys, re, glob

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
sys.path.insert(0, _HERE)

import numpy as np
import pandas as pd

import config as C

SEQ_CSV = os.path.join(C.ANALYSIS_DIR, "data", "sequence_data.csv")
EXPORT_DIR = os.path.join(C.RESULTS_DIR, "exported_state_sequences")
MODULE_LONG = os.path.join(EXPORT_DIR, "module_expression_long.csv")

if not os.path.exists(SEQ_CSV):
    raise SystemExit("sequence_data.csv not found: {}".format(SEQ_CSV))
if not os.path.isdir(EXPORT_DIR):
    raise SystemExit("No exported_state_sequences/ dir: {}".format(EXPORT_DIR))

# ---------------------------------------------------------------------------
# 1. Which clusters are REAL modules?  The downstream modularity test (run
#    outside DeepFeats) designated 39 of the 71 clusters as modules. We record
#    that set here ONLY to attach a `modular` boolean flag -- we do NOT collapse
#    the non-modular clusters into `nM`. Every cluster is expressed as its own
#    category. To get the module-only view, filter rows where modular == True.
# ---------------------------------------------------------------------------
MODULAR = {4, 5, 8, 10, 13, 15, 17, 18, 19, 20, 25, 26, 27, 28, 29, 31, 33, 36,
           37, 40, 42, 43, 44, 47, 48, 49, 50, 52, 53, 56, 57, 59, 61, 62, 63,
           66, 69, 70, 71}
MODULAR = {str(m) for m in MODULAR}          # compare as strings
print("  modular clusters (of 71): {}".format(len(MODULAR)))

# ---------------------------------------------------------------------------
# 2. Metadata lookup: (raw State, Sex, Phase, ID) -> (folder, trial, arena).
#    The folder selects the metadata CSV; the raw "Fasting state" string is the
#    join value (matches sequence_data's State). STATE_CANON maps it to a clean
#    label + ordinal for output.
# ---------------------------------------------------------------------------
def _int(s):
    m = re.search(r"-?\d+", str(s))
    return int(m.group()) if m else None

meta_lookup = {}
for folder, csv_name in C.FOLDER_TO_METADATA.items():
    path = os.path.join(C.METADATA_DIR, csv_name)
    if not os.path.exists(path):
        print("  WARNING: metadata CSV missing:", path); continue
    md = pd.read_csv(path)
    for _, r in md.iterrows():
        raw = str(r.get("Fasting state", "")).strip()
        if not raw:
            continue
        key = (raw, str(r.get("Sex", "")).strip(), str(r.get("Phase", "")).strip(), _int(r.get("ID")))
        meta_lookup[key] = (folder, _int(r.get("Trial")), _int(r.get("Arena")))
print("  metadata rows indexed:", len(meta_lookup))

# ---------------------------------------------------------------------------
# 3. Parse sequence_data. One row per sequence; pull session fields from the
#    `rownames` string (first, unnamed column).
# ---------------------------------------------------------------------------
seq = pd.read_csv(SEQ_CSV)
seq = seq.rename(columns={seq.columns[0]: "rowname"})

def field(rn, k):
    m = re.search(r"{}=([^;]*)".format(k), str(rn))
    return m.group(1) if m else None

for k in ["Mouse", "Phase", "State", "Sex"]:
    seq[k] = seq["rowname"].map(lambda x: field(x, k))
seq["Mouse"] = seq["Mouse"].astype(int)
seq["mod"] = seq["cluster"].map(lambda c: str(int(c)))     # every cluster is its own label

# Complete (zero-filled) grid uses ALL clusters present, sorted numerically.
CLUSTER_LABELS = sorted({str(int(c)) for c in seq["cluster"].unique()}, key=int)
print("  sequences: {}   sessions: {}   clusters: {}".format(len(seq),
      seq.groupby(["State", "Sex", "Phase", "Mouse"]).ngroups, len(CLUSTER_LABELS)))

# ---------------------------------------------------------------------------
# 4. Zone occupancy loader.  One CSV per session named "Trial <t> arena <a>.csv"
#    under ZONE_OCCUPANCY_ROOT/<folder>/. Columns are binary zone flags.
# ---------------------------------------------------------------------------
def load_zone(folder, trial, arena):
    path = os.path.join(C.ZONE_OCCUPANCY_ROOT, folder, "Trial {} arena {}.csv".format(trial, arena))
    if not os.path.exists(path):
        return None, None
    zdf = pd.read_csv(path)
    return list(zdf.columns), (zdf.values > 0).astype(np.int8)

# ---------------------------------------------------------------------------
# 5. Build both tables, one session at a time.
# ---------------------------------------------------------------------------
long_rows, zone_rows = [], []
n_match = n_nomatch = n_zone_ok = n_zone_missing = 0
oob_warn = 0

for (state_raw, sex, phase, mouse), g in seq.groupby(["State", "Sex", "Phase", "Mouse"]):
    loc = meta_lookup.get((state_raw, sex, phase, mouse))
    if loc is None:
        n_nomatch += 1
        continue
    n_match += 1
    folder, trial, arena = loc
    state_clean, state_ord = C.STATE_CANON.get(state_raw, (state_raw, np.nan))
    session_id = "{}/Trial {} arena {}".format(folder, trial, arena)
    mouse_uid = "{}|{}|{}".format(folder, sex, mouse)
    base = {"session_id": session_id, "folder": folder, "trial": trial, "arena": arena,
            "metabolic_state": state_clean, "metabolic_order": state_ord,
            "phase": phase, "sex": sex, "mouse_id": mouse, "mouse_uid": mouse_uid}

    # --- per-session accumulators over the full cluster universe -----------
    frame_by_mod = {m: 0 for m in CLUSTER_LABELS}    # summed sequence durations
    onset_by_mod = {m: 0 for m in CLUSTER_LABELS}    # # sequences

    zone_names, zmat = load_zone(folder, trial, arena)
    have_zone = zmat is not None
    if have_zone:
        n_zone_ok += 1
        nz = len(zone_names)
        # (cluster x zone) frame and onset accumulators
        zframe = {m: np.zeros(nz, dtype=np.int64) for m in CLUSTER_LABELS}
        zonset = {m: np.zeros(nz, dtype=np.int64) for m in CLUSTER_LABELS}
    else:
        n_zone_missing += 1

    for r in g.itertuples():
        m = r.mod
        s0 = int(r.start); s1 = int(r.stop)                 # 1-indexed, inclusive
        dur = s1 - s0 + 1
        frame_by_mod[m] += dur
        onset_by_mod[m] += 1
        if have_zone:
            lo = s0 - 1                                     # R frame -> 0-indexed row
            hi = s1                                         # python slice end (exclusive) = stop
            if hi > zmat.shape[0]:                          # clamp (shouldn't happen; verified)
                oob_warn += 1; hi = zmat.shape[0]
            block = zmat[lo:hi, :]                          # frames of this sequence
            zframe[m] += block.sum(axis=0)                 # frames in each zone
            zonset[m] += zmat[lo, :]                        # onset frame's zone membership

    total_valid = sum(frame_by_mod.values())               # all sequence frames this session
    for m in CLUSTER_LABELS:
        long_rows.append({**base, "module": m, "modular": (m in MODULAR),
                          "frame_count": int(frame_by_mod[m]),
                          "onset_count": int(onset_by_mod[m]),
                          "total_valid_frames": int(total_valid),
                          "occupancy_frac": (frame_by_mod[m] / total_valid) if total_valid else np.nan})

    if have_zone:
        zone_valid = {zi: int(sum(zframe[m][zi] for m in CLUSTER_LABELS)) for zi in range(nz)}
        for m in CLUSTER_LABELS:
            for zi, zname in enumerate(zone_names):
                zone_rows.append({**base, "module": m, "modular": (m in MODULAR), "zone": zname,
                                  "frame_count": int(zframe[m][zi]),
                                  "onset_count": int(zonset[m][zi]),
                                  "total_valid_frames": int(total_valid),
                                  "zone_valid_frames": zone_valid[zi],
                                  "occupancy_frac": (zframe[m][zi] / total_valid) if total_valid else np.nan})

# ---------------------------------------------------------------------------
# 6. Write + audit.
# ---------------------------------------------------------------------------
long_path = os.path.join(EXPORT_DIR, "module_expression_long.csv")
zone_path = os.path.join(EXPORT_DIR, "module_zone_expression_long.csv")
pd.DataFrame(long_rows).to_csv(long_path, index=False)
pd.DataFrame(zone_rows).to_csv(zone_path, index=False)

print("\n  sessions matched to metadata : {}".format(n_match))
print("  sessions with NO metadata row: {}".format(n_nomatch))
print("  zone CSV found / missing     : {} / {}".format(n_zone_ok, n_zone_missing))
if oob_warn:
    print("  WARNING: {} sequences ran past the zone array end (clamped)".format(oob_warn))
print("  cluster labels: {}  (of which modular: {})".format(len(CLUSTER_LABELS), len(MODULAR)))
print("  -> {} cluster rows, {} cluster x zone rows".format(len(long_rows), len(zone_rows)))
print("\n  saved -> {}".format(long_path))
print("  saved -> {}".format(zone_path))
print("\n  NOTE: every cluster (all {}) is its own row; nothing is collapsed to nM.".format(len(CLUSTER_LABELS)))
print("        The `modular` column flags the {} real modules -- filter".format(len(MODULAR)))
print("        modular==True for the module-only view. onset_count = # sequence")
print("        instances (modular labels == RData Freq); frame_count = summed")
print("        sequence durations (TIME occupancy).")
