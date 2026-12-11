# reticulate::use_condaenv(condaenv = 'shmoseq', required = T)
"""
09b_micromotif_expression_table.py — micro-motif expression tables for the
scale-comparison modeling (companion to 09, which makes the hidden-state ones).

Produces, in the SAME tidy-long format as 09 but with category column
`micro_motif`, the per-session micro-motif occupancy so the GLM script can
compare the micro-motif scale to the hidden-state scale on equal footing:

  * mm_expression_long.csv       one row per (session x micro_motif)
  * mm_zone_expression_long.csv  one row per (session x micro_motif x zone)
  * mm_session_metadata.csv      one row per session

Source of per-frame labels: the raw k=21 micro-motif arrays in MM_LABELS_ROOT
(NOT 08's decoded states). So this does not depend on the model fit and can be
run any time. Frames with label -1 (mouse absent) are excluded; occupancy is a
fraction of that session's valid frames.

Caveat: the micro-motif valid-frame set is the raw -1 mask; the hidden-state
export additionally dropped sub-threshold (<MIN_SEG_LEN) bouts, so the two
scales' denominators differ very slightly. Occupancy fractions normalize this;
it is negligible but noted.
"""
import os, sys, re, glob, pickle
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
sys.path.insert(0, _HERE)

import numpy as np
import pandas as pd
import config as C

OUT_DIR = os.path.join(C.RESULTS_DIR, "exported_state_sequences")
os.makedirs(OUT_DIR, exist_ok=True)
n_cat = int(C.N_SYLLABLES)  # 21 micro-motifs

# --- metadata lookup (identical join to 09) --------------------------------
def _int(s):
    m = re.search(r"\d+", str(s));  return int(m.group()) if m else None

lookup = {}
for folder, csv_name in C.FOLDER_TO_METADATA.items():
    path = os.path.join(C.METADATA_DIR, csv_name)
    if not os.path.exists(path):
        print("  WARNING: metadata CSV missing:", path); continue
    for _, r in pd.read_csv(path).iterrows():
        tr, ar = _int(r.get("Trial")), _int(r.get("Arena"))
        if tr is None or ar is None:
            continue
        lookup[(folder, tr, ar)] = {
            "metabolic_state_raw": str(r.get("Fasting state", "")).strip(),
            "mouse_id": r.get("ID"), "sex": str(r.get("Sex", "")).strip(),
            "phase": str(r.get("Phase", "")).strip()}

def load_zone_csv(folder, stem):
    p = os.path.join(C.ZONE_OCCUPANCY_ROOT, folder, stem + ".csv")
    if not os.path.exists(p):
        return None, None
    zdf = pd.read_csv(p)
    return list(zdf.columns), (zdf.values > 0).astype(np.int8)

# --- walk the raw micro-motif label files -----------------------------------
long_rows, zone_rows, sess_rows = [], [], []
n_files = n_zone_ok = n_no_emerge = 0
for folder in C.LABEL_STATE_DIRS:
    fdir = os.path.join(C.MM_LABELS_ROOT, folder)
    if not os.path.isdir(fdir):
        print("  WARNING: missing label folder", fdir); continue
    for fname in sorted(f for f in os.listdir(fdir) if f.endswith(".pkl")):
        m = re.search(r"trial\s*(\d+)\s*arena\s*(\d+)", fname, re.IGNORECASE)
        if not m:
            continue
        trial, arena = int(m.group(1)), int(m.group(2))
        stem = os.path.splitext(fname)[0]
        with open(os.path.join(fdir, fname), "rb") as fh:
            d = pickle.load(fh)
        arr = next((np.asarray(d[k]) for k in d if int(k) == C.K_MM_KEY), None)
        if arr is None:
            print("  WARNING: k=%d not in %s" % (C.K_MM_KEY, fname)); continue

        valid = arr[arr >= 0]
        total_valid = int(valid.size)

        # EMERGENCE FILTER: no valid micro-motif frames (every frame == -1) means
        # the mouse never emerged into the arena. Such sessions carry no behavior
        # and must not appear in ANY modeling table (project rule), so skip the
        # whole session before it is added to sess/long/zone rows.
        if total_valid == 0:
            n_no_emerge += 1
            continue
        n_files += 1

        frame_counts = np.bincount(valid, minlength=n_cat) if total_valid else np.zeros(n_cat, int)
        prev = np.concatenate([[-999], arr[:-1]]); is_onset = (arr != prev)
        onset_counts = np.array([int(np.sum((arr == s) & is_onset)) for s in range(n_cat)])

        meta = lookup.get((folder, trial, arena))
        if meta is not None:
            raw = meta["metabolic_state_raw"]
            state_clean, state_ord = C.STATE_CANON.get(raw, (raw if raw else "UNKNOWN", np.nan))
            mouse_id, sex, phase = meta["mouse_id"], meta["sex"], meta["phase"]
        else:
            state_clean, state_ord, mouse_id, sex, phase = "UNMATCHED", np.nan, "", "", ""

        session_id = "{}/{}".format(folder, stem)
        base = {"session_id": session_id, "folder": folder, "trial": trial, "arena": arena,
                "metabolic_state": state_clean, "metabolic_order": state_ord,
                "phase": phase, "sex": sex, "mouse_id": mouse_id,
                "mouse_uid": "{}|{}|{}".format(folder, sex, mouse_id)}
        sess_rows.append({**base, "total_valid_frames": total_valid})
        for s in range(n_cat):
            long_rows.append({**base, "micro_motif": s,
                              "frame_count": int(frame_counts[s]), "onset_count": int(onset_counts[s]),
                              "total_valid_frames": total_valid,
                              "occupancy_frac": (frame_counts[s] / total_valid) if total_valid else np.nan})

        # --- micro-motif x zone (center-aligned: state[i] <-> zone[i+1]) ----
        zone_names, zmat = load_zone_csv(folder, stem)
        if zmat is None:
            continue
        n_zone_ok += 1
        off = 1; L = min(len(arr), zmat.shape[0] - off)
        a = arr[:L]; onset_a = is_onset[:L]; valid_a = a >= 0
        for zi, zname in enumerate(zone_names):
            zin = zmat[off:off + L, zi] == 1
            sel = valid_a & zin
            zone_valid = int(sel.sum())
            fc = np.bincount(a[sel], minlength=n_cat) if zone_valid else np.zeros(n_cat, int)
            omask = onset_a & valid_a & zin
            oc = np.bincount(a[omask], minlength=n_cat) if omask.any() else np.zeros(n_cat, int)
            for s in range(n_cat):
                zone_rows.append({**base, "micro_motif": s, "zone": zname,
                                  "frame_count": int(fc[s]), "onset_count": int(oc[s]),
                                  "total_valid_frames": total_valid, "zone_valid_frames": zone_valid,
                                  "occupancy_frac": (fc[s] / total_valid) if total_valid else np.nan})

pd.DataFrame(long_rows).to_csv(os.path.join(OUT_DIR, "mm_expression_long.csv"), index=False)
pd.DataFrame(zone_rows).to_csv(os.path.join(OUT_DIR, "mm_zone_expression_long.csv"), index=False)
pd.DataFrame(sess_rows).to_csv(os.path.join(OUT_DIR, "mm_session_metadata.csv"), index=False)
print("  micro-motif sessions:", n_files, " with zone CSV:", n_zone_ok,
      " | non-emergence sessions skipped:", n_no_emerge)
print("  -> mm_expression_long.csv ({} rows), mm_zone_expression_long.csv ({} rows)".format(
    len(long_rows), len(zone_rows)))
print("  saved in", OUT_DIR)
