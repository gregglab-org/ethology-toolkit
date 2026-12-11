# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)
"""
Permutation test: are transitions more ordered (lower joint entropy) than if
units occurred in random order?

Run separately for every metabolic state x phase group (10 groups), and once for
all sessions together (overall result).

Micro-motifs
    Frame labels are collapsed into runs (consecutive identical labels), so a
    motif never follows itself. Invalid frames (-1) split a session into
    stretches. Each stretch is shuffled separately, never placing two identical
    runs next to each other (so the null, like the data, has no self-transitions).
Modules
    One token per excursion; each session is one sequence. Consecutive
    excursions of the same module are kept (self-transitions allowed), and each
    session is shuffled with a plain random permutation.

Statistic: joint entropy (bits) of the (previous, next) counts pooled over the
sessions of a group; lower = more ordered. p = share of null samples with
entropy <= observed. Benjamini-Hochberg correction across the 10 groups.

Runs top to bottom, as a script or chunk by chunk in an interactive session.
Requires numpy, pandas, matplotlib and numba.
"""
import pickle
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numba import njit

# Embed fonts as TrueType in saved PDFs, so text stays editable (e.g. in Illustrator)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ============================== settings ==============================

N_PERM = 10000          # null samples per level
SEED = 0
# Micro-motif shuffle: swaps attempted in a stretch of L runs = SWAP_FACTOR * L * ln(L).
# Random swaps fully mix L items after about 0.5 * L * ln(L) accepted swaps;
# about 70% of attempts are accepted here, so 1.0 is roughly 1.4x that.
SWAP_FACTOR = 1.0

# Repository root. Interactive sessions have no __file__, so the path is set by hand there.
try:
    REPO = Path(__file__).resolve().parents[4]
except NameError:
    REPO = Path(r"C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar")

MM_DIR = REPO / "analysis/03-micro_motifs/data/MM_cluster_labels/3-frame"
META_DIR = REPO / "master_data/raw/meta_data"
MODULE_CSV = REPO / "analysis/11-hidden_markov/data/sequence_data.csv"
OUT_DIR = REPO / "analysis/08-transition_analysis/code/october_revisions/results"

# Raw metabolic-state strings in the metadata -> short labels
STATES = {"Fed": "Fed",
          "24hr fast": "24h fast",
          "72hr fast": "72h fast",
          "72hr fast + 12hr refeed": "12h refed",
          "72hr fast + 1 week refeed": "1wk refed"}

# The micro-motif label folders are experiment batches (not metabolic states);
# each batch has its own metadata file listing the sessions it contains.
BATCH_METADATA = {"24hr_fast": "foraging_metadata_24hr_fast.csv",
                  "72hr_fast": "foraging_metadata_72hr_fast.csv",
                  "refed": "foraging_metadata_refed.csv"}

N_MOTIFS = 21          # the label files hold several k-means solutions; we use k = 21

# The 39 canonical modules. All other DeepFeats clusters are non-modular (NM).
MODULES = [4, 5, 8, 10, 13, 15, 17, 18, 19, 20, 25, 26, 27, 28, 29, 31, 33, 36, 37,
           40, 42, 43, 44, 47, 48, 49, 50, 52, 53, 56, 57, 59, 61, 62, 63, 66, 69, 70, 71]
N_MODULE_TOKENS = len(MODULES) + 1   # token 0 = NM, tokens 1..39 = the modules

# Mice excluded by the team, as "ID_Sex_raw metabolic state" (e.g. "11_Male_72hr fast").
# Both are already absent from the module file; they are removed here from the micro-motifs.
EXCLUDED_MICE = ["11_Male_72hr fast", "3_Male_Fed"]


# ============================== reading data ==============================
# Both readers return a table with one row per session and columns
#   state, phase : the session's metabolic state and phase
#   stretches    : list of 1-D integer arrays. Each array is an unbroken sequence
#                  of units; transitions are counted within an array, never
#                  between arrays, and each array is shuffled on its own.

def first_number(text):
    """'Trial     12' -> 12"""
    return int(re.search(r"\d+", str(text)).group())


def read_session_metadata():
    """Dictionary (batch, trial, arena) -> (metabolic state, phase, mouse), one entry per session.
    mouse = "ID_Sex_raw metabolic state", the same name format as EXCLUDED_MICE."""
    lookup = {}
    for batch, filename in BATCH_METADATA.items():
        meta = pd.read_csv(META_DIR / filename)
        meta = meta.dropna(subset=["Trial", "Arena", "Phase", "Fasting state"])   # skip blank rows
        for _, row in meta.iterrows():
            key = (batch, first_number(row["Trial"]), first_number(row["Arena"]))
            raw_state = row["Fasting state"].strip()
            mouse = f"{int(row['ID'])}_{str(row['Sex']).strip()}_{raw_state}"
            lookup[key] = (STATES[raw_state], row["Phase"].strip(), mouse)
    return lookup


def frames_to_stretches(labels):
    """Collapse per-frame labels into runs and split them at invalid frames.

    Example: labels    5 5 5 2 2 -1 -1 2 7 7
             runs      5     2    -1    2 7
             stretches [5, 2]           [2, 7]
    """
    is_run_start = np.r_[True, labels[1:] != labels[:-1]]   # True where the label changes
    runs = labels[is_run_start]                             # one label per run (invalid runs included)
    invalid = np.flatnonzero(runs < 0)
    pieces = np.split(runs, invalid)                        # each piece starts at an invalid run ...
    pieces = [p[p >= 0] for p in pieces]                    # ... which is then removed
    return [p.astype(np.int64) for p in pieces if len(p) > 0]


def read_micro_motif_sessions():
    metadata = read_session_metadata()
    sessions = []
    for batch in BATCH_METADATA:
        for path in sorted((MM_DIR / batch).glob("*.pkl")):        # one file per session
            trial, arena = map(int, re.findall(r"\d+", path.stem))  # file name "Trial 3 arena 2"
            if (batch, trial, arena) not in metadata:
                continue
            state, phase, mouse = metadata[(batch, trial, arena)]
            if mouse in EXCLUDED_MICE:
                continue                                            # excluded by the team
            with open(path, "rb") as f:
                solutions = pickle.load(f)                          # {k: one label per frame}
            labels = next(np.asarray(v) for k, v in solutions.items() if int(k) == N_MOTIFS)
            if (labels >= 0).sum() == 0:
                continue                                            # mouse never emerged
            sessions.append(dict(mouse=mouse, state=state, phase=phase,
                                 stretches=frames_to_stretches(labels)))
    return pd.DataFrame(sessions)


def read_module_sessions():
    """sequence_data.csv has one row per excursion: 'file' = session, 'seq' = order
    within the session, 'cluster' = DeepFeats cluster. The first column is a text
    label containing 'Phase=...;State=...;' for the session."""
    excursions = pd.read_csv(MODULE_CSV)
    fields = excursions.iloc[:, 0].str.extract(r"Mouse=([^;]+);.*?Phase=([^;]+);State=([^;]+);Sex=([^;]+);")
    excursions["mouse"] = fields[0] + "_" + fields[3] + "_" + fields[2]   # same format as EXCLUDED_MICE
    excursions["phase"] = fields[1]
    excursions["state"] = fields[2].map(STATES)
    excursions = excursions[~excursions["mouse"].isin(EXCLUDED_MICE)]
    module_token = {m: i + 1 for i, m in enumerate(MODULES)}
    excursions["token"] = excursions["cluster"].map(module_token).fillna(0).astype(np.int64)  # NM -> 0

    sessions = []
    for _, ex in excursions.groupby("file"):
        ex = ex.sort_values("seq")
        sessions.append(dict(mouse=ex["mouse"].iloc[0], state=ex["state"].iloc[0], phase=ex["phase"].iloc[0],
                             stretches=[ex["token"].to_numpy()]))   # the whole session is one sequence
    return pd.DataFrame(sessions)


# ============================== statistic ==============================

def session_counts(stretches, n_units):
    """Flattened n_units x n_units matrix of (previous, next) counts for one session."""
    counts = np.zeros(n_units * n_units)
    for x in stretches:
        counts += np.bincount(x[:-1] * n_units + x[1:], minlength=n_units * n_units)
    return counts


def joint_entropy(counts):
    """Entropy (bits) of a count matrix treated as one distribution over pairs."""
    p = counts[counts > 0] / counts.sum()
    return -(p * np.log2(p)).sum()


# ============================== shuffles ==============================

@njit
def seed_numba(seed):
    np.random.seed(seed)          # numba keeps its own random generator


@njit
def swap_without_repeats(x, n_swaps):
    """Shuffle x in place by random swaps that never create identical neighbours.

    Each attempt picks two positions at random and swaps them; the swap is undone
    if either moved unit now sits next to an identical unit. The positions are
    chosen without looking at the units, so every swap is as likely to be undone
    as made, and with enough swaps every repeat-free ordering is equally likely.
    """
    n = len(x)
    for _ in range(n_swaps):
        i = np.random.randint(n)
        j = np.random.randint(n)
        if x[i] == x[j]:
            continue
        x[i], x[j] = x[j], x[i]
        bad = ((i > 0 and x[i - 1] == x[i]) or (i < n - 1 and x[i + 1] == x[i]) or
               (j > 0 and x[j - 1] == x[j]) or (j < n - 1 and x[j + 1] == x[j]))
        if bad:
            x[i], x[j] = x[j], x[i]


def shuffle_runs(x, rng):
    """Micro-motifs: a repeat-free shuffle of one stretch (returns a new array)."""
    y = x.copy()
    if len(y) > 2:
        swap_without_repeats(y, int(SWAP_FACTOR * len(y) * np.log(len(y))))
    return y


def shuffle_excursions(x, rng):
    """Modules: a plain random permutation of one session (self-transitions allowed)."""
    return rng.permutation(x)


# ============================== the test ==============================

def benjamini_hochberg(p):
    p = np.asarray(p)
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1)
    return out


def test_level(data, n_units, shuffle, level, rng):
    """Observed and null entropy for every state x phase group and for all sessions.

    data    : one row per session (see 'reading data')
    shuffle : function shuffling one stretch (shuffle_runs or shuffle_excursions)
    Each null sample shuffles every stretch of every session once, independently,
    starting from the observed order. Each group's null value is computed from its
    own sessions, the overall value from all sessions.

    Returns
      rows : table, one row per group (observed, null summary, p)
      null : table, one column per group ("phase | state"), N_PERM null entropies each
    """
    # session indices for each (phase, state) group, plus one group with all sessions
    groups = {key: idx.to_numpy() for key, idx in data.groupby(["phase", "state"]).groups.items()}
    groups[("all", "all")] = np.arange(len(data))

    def group_entropies(counts):            # counts: one row of pair counts per session
        return {key: joint_entropy(counts[idx].sum(axis=0)) for key, idx in groups.items()}

    observed = group_entropies(np.array([session_counts(s, n_units) for s in data["stretches"]]))

    null = {key: np.empty(N_PERM) for key in groups}
    start = time.time()
    for k in range(N_PERM):
        # one null sample: shuffle every stretch, recount, compute each group's entropy
        counts = np.array([session_counts([shuffle(x, rng) for x in stretches], n_units)
                           for stretches in data["stretches"]])
        for key, h in group_entropies(counts).items():
            null[key][k] = h
        if (k + 1) % 50 == 0 or k + 1 == N_PERM:
            print(f"{level}: {k + 1}/{N_PERM} null samples, {time.time() - start:.0f} s")

    rows = []
    for (phase, state), idx in groups.items():
        h, h_null = observed[(phase, state)], null[(phase, state)]
        rows.append(dict(level=level, phase=phase, state=state, n_sessions=len(idx),
                         H_obs=h, H_null_mean=h_null.mean(), H_null_sd=h_null.std(),
                         delta_H=h - h_null.mean(),
                         p=(1 + (h_null <= h).sum()) / (1 + N_PERM)))
    rows = pd.DataFrame(rows)
    by_group = rows["phase"] != "all"                       # BH over the 10 groups only
    rows.loc[by_group, "p_BH"] = benjamini_hochberg(rows.loc[by_group, "p"])
    null = pd.DataFrame({f"{phase} | {state}": v for (phase, state), v in null.items()})
    return rows, null


# ============================== plotting ==============================

def save_figure(fig, save_name):
    """Save fig as a PDF in the results folder, unless save_name is None."""
    if save_name is not None:
        OUT_DIR.mkdir(exist_ok=True)
        path = (OUT_DIR / save_name).with_suffix(".pdf")
        fig.savefig(path)
        print("saved", path)


def plot_null(rows, null, title, save_name=None):
    """One panel per group: histogram of the null entropies, observed value as a red line.
    save_name: PDF file name in the results folder, or None to only show the figure.

    The x-axis spans both the null and the observed value, so when the observed
    value is far outside the null (micro-motifs), the null collapses to a single bar.
    """
    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    for ax, (_, r) in zip(axes.flat, rows.iterrows()):
        values = null[f"{r['phase']} | {r['state']}"]
        lo, hi = min(values.min(), r["H_obs"]), max(values.max(), r["H_obs"])
        pad = 0.05 * (hi - lo)
        # bins span the whole axis, so a very narrow null still shows as a visible bar
        ax.hist(values, bins=np.linspace(lo - pad, hi + pad, 60), color="grey")
        ax.axvline(r["H_obs"], color="red")
        ax.set_xlim(lo - pad, hi + pad)
        # BH-corrected p for the 10 groups; the all-sessions test is not part of the correction
        p_label = (f"p = {r['p']:.4f} (not corrected)" if pd.isna(r["p_BH"])
                   else f"p (BH-corrected) = {r['p_BH']:.4f}")
        ax.set_title(f"{r['phase']} {r['state']}\n{p_label}", fontsize=9)
        ax.set_xlabel("joint entropy (bits)")
    for ax in axes.flat[len(rows):]:
        ax.axis("off")                                     # 11 groups on a 3 x 4 grid
    fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, save_name)
    plt.show()
    return fig


# ============================== run ==============================

rng = np.random.default_rng(SEED)
seed_numba(SEED)

mm_sessions = read_micro_motif_sessions()
module_sessions = read_module_sessions()

N_PERM = 10000
mm_results, mm_null = test_level(mm_sessions, N_MOTIFS, shuffle_runs, "micro-motif runs", rng)
print(mm_results)

N_PERM = 100000
module_results, module_null = test_level(module_sessions, N_MODULE_TOKENS, shuffle_excursions,
                                         "modules", rng)
print(module_results)

# Save group results and full null distributions (plots can be redone later from the CSVs)
OUT_DIR.mkdir(exist_ok=True)
pd.concat([mm_results, module_results]).to_csv(OUT_DIR / "nonrandomness_joint_entropy.csv", index=False)
mm_null.to_csv(OUT_DIR / "nonrandomness_null_micro_motifs.csv", index=False)
module_null.to_csv(OUT_DIR / "nonrandomness_null_modules.csv", index=False)
print("saved to", OUT_DIR)

# Visual check: null histograms with the observed values
plot_null(mm_results, mm_null, "Micro-motif runs: null joint entropy (grey) vs observed (red)",
          save_name="nonrandomness_null_micro_motifs.pdf")
plot_null(module_results, module_null, "Modules: null joint entropy (grey) vs observed (red)",
          save_name="nonrandomness_null_modules.pdf")
