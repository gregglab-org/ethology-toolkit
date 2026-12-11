"""
Frame counts of each micro-motif (k = 21) per session, i.e. per mouse x phase,
with the session's metadata. Temporary table; not part of the transition analysis.

Metadata: master_data/raw/meta_data/foraging_metadata_*.csv, one row per session.
The micro-motif label folders are experiment batches, and the batch name picks
which metadata file to use; a session is matched by (batch, trial, arena).

Animal identity: numeric mouse IDs are reused across sexes and experiments, but
(ID, sex, metabolic state) identifies one animal (each mouse was tested in one
state only, and every such combination has exactly one Exploration and one
Foraging session). 'animal_id' is built from those three fields.

Runs top to bottom, as a script or chunk by chunk.
"""
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    REPO = Path(__file__).resolve().parents[4]
except NameError:
    REPO = Path(r"C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar")

MM_DIR = REPO / "analysis/03-micro_motifs/data/MM_cluster_labels/3-frame"
META_DIR = REPO / "master_data/raw/meta_data"
OUT = REPO / "analysis/08-transition_analysis/code/october_revisions/motif_counts_per_session.csv"
N_MOTIFS = 21
BATCH_METADATA = {"24hr_fast": "foraging_metadata_24hr_fast.csv",
                  "72hr_fast": "foraging_metadata_72hr_fast.csv",
                  "refed": "foraging_metadata_refed.csv"}


def first_number(text):
    """'Trial     12' -> 12"""
    return int(re.search(r"\d+", str(text)).group())


# ---- metadata: one row per session ----
meta = []
for batch, filename in BATCH_METADATA.items():
    m = pd.read_csv(META_DIR / filename).dropna(subset=["Trial", "Arena", "Phase", "Fasting state"])
    m["batch"] = batch
    meta.append(m)
meta = pd.concat(meta, ignore_index=True)
meta["trial"] = meta["Trial"].map(first_number)
meta["arena"] = meta["Arena"].map(first_number)
for col in ["Phase", "Sex", "Fasting state"]:
    meta[col] = meta[col].str.strip()
meta["ID"] = meta["ID"].astype(int)
meta["animal_id"] = meta["ID"].astype(str) + "_" + meta["Sex"] + "_" + meta["Fasting state"]

# check the identity rule: every animal has exactly one Exploration and one Foraging session
phases_per_animal = meta.groupby("animal_id")["Phase"].apply(sorted)
assert all(p == ["Exploration", "Foraging"] for p in phases_per_animal), "animal_id is not unique"

# ---- frame counts from the label files ----
counts = []
for batch in BATCH_METADATA:
    for path in sorted((MM_DIR / batch).glob("*.pkl")):              # one file per session
        trial, arena = map(int, re.findall(r"\d+", path.stem))        # "Trial 3 arena 2"
        with open(path, "rb") as f:
            solutions = pickle.load(f)                                # {k: one label per frame}
        labels = next(np.asarray(v) for k, v in solutions.items() if int(k) == N_MOTIFS)
        # bincount of label + 1 puts -1 in column 0 and motif m in column m + 1
        c = np.bincount(labels.astype(int) + 1, minlength=N_MOTIFS + 1)
        row = dict(batch=batch, trial=trial, arena=arena, n_frames=len(labels))
        row.update({"mm_-1": c[0]})
        row.update({f"mm_{m}": c[m + 1] for m in range(N_MOTIFS)})
        counts.append(row)
counts = pd.DataFrame(counts)

# ---- join and save ----
table = meta.merge(counts, on=["batch", "trial", "arena"], how="outer", indicator=True)
# Label files with no metadata row are left out. In the current data these are 11 empty
# arenas (every frame -1) and 3 refed sessions with behavior (Trial 15 arena 1,
# Trial 16 arena 1, Trial 17 arena 3) that the metadata does not list.
print(table["_merge"].value_counts().rename({"left_only": "metadata only (no label file)",
                                             "right_only": "label file only (no metadata)"}))
table = table[table["_merge"] == "both"].drop(columns="_merge")
table["emerged"] = table["mm_-1"] < table["n_frames"]                 # False: every frame is -1

table = table.rename(columns={"ID": "mouse_id", "Sex": "sex", "Phase": "phase",
                              "Fasting state": "metabolic_state", "Age": "age",
                              "Latency to emerge": "latency_to_emerge"})
table["mouse_id"] = table["mouse_id"].astype(int)          # the outer join had made it float
first = ["animal_id", "mouse_id", "sex", "metabolic_state", "phase", "age", "latency_to_emerge",
         "batch", "trial", "arena", "emerged", "n_frames"]
table = table[first + [c for c in table.columns if c.startswith("mm_")]]
table = table.sort_values(["metabolic_state", "animal_id", "phase"])
table.to_csv(OUT, index=False)
print(len(table), "sessions,", table["animal_id"].nunique(), "animals ->", OUT)
