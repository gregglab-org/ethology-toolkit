# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)
"""
Total transition counts, for micro-motifs and modules, to go alongside the cell-wise
significance heatmaps of transition_rules_motifs_and_modules.py.

  Micro-motifs: run level. Consecutive frames with the same label are collapsed into one
                run, so a motif never follows itself; no transition is counted into or out
                of invalid frames (-1).
  Modules:      one token per excursion (NM or one of the 39 canonical modules); every
                pair of consecutive excursions in a session is a transition, including a
                module followed by itself.

The mice in EXCLUDED_MICE are left out (94 mice, 188 sessions per level).

Figures (PDFs with editable text, in the results folder), for each level:
  transition_counts_<level>_all.pdf       one table: counts summed over all sessions
  transition_counts_<level>_by_group.pdf  one table per phase x metabolic state
Colour is log10(count) so that rare and common transitions are both visible; cells with
zero count are grey. The tables themselves are also saved as CSVs (rows = previous unit,
columns = next unit).

Runs top to bottom, as a script or chunk by chunk. Requires numpy, pandas, matplotlib.
"""
import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

# Embed fonts as TrueType in saved PDFs, so text stays editable (e.g. in Illustrator)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ============================== settings ==============================

try:
    REPO = Path(__file__).resolve().parents[4]
except NameError:     # interactive sessions have no __file__
    REPO = Path(r"C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar")

MM_DIR = REPO / "analysis/03-micro_motifs/data/MM_cluster_labels/3-frame"
META_DIR = REPO / "master_data/raw/meta_data"
MODULE_CSV = REPO / "analysis/11-hidden_markov/data/sequence_data.csv"
OUT_DIR = REPO / "analysis/08-transition_analysis/code/october_revisions/results"

N_MOTIFS = 21          # the label files hold several k-means solutions; we use k = 21
# The 39 canonical modules. All other DeepFeats clusters are non-modular (NM).
MODULES = [4, 5, 8, 10, 13, 15, 17, 18, 19, 20, 25, 26, 27, 28, 29, 31, 33, 36, 37,
           40, 42, 43, 44, 47, 48, 49, 50, 52, 53, 56, 57, 59, 61, 62, 63, 66, 69, 70, 71]
N_MODULE_TOKENS = len(MODULES) + 1   # token 0 = NM, tokens 1..39 = the modules

STATES = {"Fed": "Fed", "24hr fast": "24h fast", "72hr fast": "72h fast",
          "72hr fast + 12hr refeed": "12h refed", "72hr fast + 1 week refeed": "1wk refed"}
STATE_ORDER = ["Fed", "24h fast", "72h fast", "12h refed", "1wk refed"]
BATCH_METADATA = {"24hr_fast": "foraging_metadata_24hr_fast.csv",
                  "72hr_fast": "foraging_metadata_72hr_fast.csv",
                  "refed": "foraging_metadata_refed.csv"}
# Mice excluded by the team, as "ID_Sex_raw metabolic state"
EXCLUDED_MICE = ["11_Male_72hr fast", "3_Male_Fed"]


# ============================== reading data ==============================
# (same readers as transition_rules_motifs_and_modules.py)
# Each returns a table with one row per session: mouse, state, phase, and
#   counts: square array; counts[i, j] = number of times unit i was followed by unit j

def first_number(text):
    """'Trial     12' -> 12"""
    return int(re.search(r"\d+", str(text)).group())


def read_session_metadata():
    """Dictionary (batch, trial, arena) -> (metabolic state, phase, mouse)."""
    lookup = {}
    for batch, filename in BATCH_METADATA.items():
        meta = pd.read_csv(META_DIR / filename).dropna(subset=["Trial", "Arena", "Phase", "Fasting state"])
        for _, row in meta.iterrows():
            key = (batch, first_number(row["Trial"]), first_number(row["Arena"]))
            raw_state = row["Fasting state"].strip()
            mouse = f"{int(row['ID'])}_{str(row['Sex']).strip()}_{raw_state}"
            lookup[key] = (STATES[raw_state], row["Phase"].strip(), mouse)
    return lookup


def run_transition_counts(frame_labels):
    """21 x 21 counts of (previous run's motif, next run's motif) for one session."""
    run_starts = np.r_[True, frame_labels[1:] != frame_labels[:-1]]   # True where the label changes
    run_labels = frame_labels[run_starts]                             # one label per run, -1 runs kept
    previous, following = run_labels[:-1], run_labels[1:]
    both_valid = (previous >= 0) & (following >= 0)                   # skip pairs touching a -1 run
    flat_index = previous[both_valid] * N_MOTIFS + following[both_valid]
    return np.bincount(flat_index, minlength=N_MOTIFS * N_MOTIFS).reshape(N_MOTIFS, N_MOTIFS)


def read_motif_sessions():
    metadata = read_session_metadata()
    sessions = []
    for batch in BATCH_METADATA:
        for path in sorted((MM_DIR / batch).glob("*.pkl")):           # one file per session
            trial, arena = map(int, re.findall(r"\d+", path.stem))     # file name "Trial 3 arena 2"
            if (batch, trial, arena) not in metadata:
                continue                                               # empty arena, or not in the metadata
            state, phase, mouse = metadata[(batch, trial, arena)]
            if mouse in EXCLUDED_MICE:
                continue                                               # excluded by the team
            with open(path, "rb") as f:
                solutions = pickle.load(f)                             # {k: one label per frame}
            frame_labels = next(np.asarray(v) for k, v in solutions.items() if int(k) == N_MOTIFS)
            frame_labels = frame_labels.astype(np.int64)
            if (frame_labels >= 0).sum() == 0:
                continue                                               # mouse never emerged
            sessions.append(dict(mouse=mouse, state=state, phase=phase,
                                 counts=run_transition_counts(frame_labels)))
    return pd.DataFrame(sessions)


def read_module_sessions():
    """sequence_data.csv: one row per excursion; 'file' = session, 'seq' = order, 'cluster' = DeepFeats cluster."""
    excursions = pd.read_csv(MODULE_CSV)
    fields = excursions.iloc[:, 0].str.extract(r"Mouse=([^;]+);.*?Phase=([^;]+);State=([^;]+);Sex=([^;]+);")
    excursions["mouse"] = fields[0] + "_" + fields[3] + "_" + fields[2]
    excursions["phase"] = fields[1]
    excursions["state"] = fields[2].map(STATES)
    excursions = excursions[~excursions["mouse"].isin(EXCLUDED_MICE)]
    module_token = {module: token + 1 for token, module in enumerate(MODULES)}
    excursions["token"] = excursions["cluster"].map(module_token).fillna(0).astype(np.int64)  # NM -> 0

    sessions = []
    for _, session in excursions.groupby("file"):
        tokens = session.sort_values("seq")["token"].to_numpy()       # modules in excursion order
        counts = np.zeros((N_MODULE_TOKENS, N_MODULE_TOKENS), dtype=np.int64)
        np.add.at(counts, (tokens[:-1], tokens[1:]), 1)                # consecutive excursions, repeats included
        sessions.append(dict(mouse=session["mouse"].iloc[0], state=session["state"].iloc[0],
                             phase=session["phase"].iloc[0], counts=counts))
    return pd.DataFrame(sessions)


# ============================== plotting ==============================

def save_figure(fig, save_name):
    """Save fig as a PDF in the results folder, unless save_name is None."""
    if save_name is not None:
        path = (OUT_DIR / save_name).with_suffix(".pdf")
        fig.savefig(path)
        print("saved", path)


def draw_counts(ax, table, tick_labels, unit_name, norm):
    """One heatmap of a count table: log colour scale, zero counts grey."""
    ax.set_facecolor("lightgrey")                                  # shows through where counts are 0
    shown = np.where(table > 0, table, np.nan)                     # NaN = not drawn
    image = ax.imshow(shown, cmap="viridis", norm=norm)
    ticks = np.arange(len(tick_labels))
    ax.set_xticks(ticks, tick_labels, rotation=90, fontsize=6)
    ax.set_yticks(ticks, tick_labels, fontsize=6)
    ax.set_xlabel(f"next {unit_name}")
    ax.set_ylabel(f"previous {unit_name}")
    return image


def plot_all_counts(table, tick_labels, unit_name, title, save_name=None):
    """Counts summed over all sessions, one heatmap."""
    norm = LogNorm(vmin=1, vmax=table.max())
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    image = draw_counts(ax, table, tick_labels, unit_name, norm)
    ax.set_title(f"{title}\n{int(table.sum()):,} transitions", fontsize=10)
    fig.colorbar(image, ax=ax, shrink=0.8, label="number of transitions (log scale; grey = 0)")
    save_figure(fig, save_name)
    plt.show()
    return fig


def plot_counts_by_group(sessions, tick_labels, unit_name, title, save_name=None):
    """One heatmap per phase x metabolic state, all on the same colour scale."""
    tables = {(phase, state): np.sum(list(group["counts"]), axis=0)
              for (phase, state), group in sessions.groupby(["phase", "state"])}
    norm = LogNorm(vmin=1, vmax=max(t.max() for t in tables.values()))
    fig, axes = plt.subplots(2, 5, figsize=(22, 9.5), constrained_layout=True)
    for row, phase in enumerate(["Exploration", "Foraging"]):
        for column, state in enumerate(STATE_ORDER):
            ax = axes[row, column]
            table = tables[(phase, state)]
            image = draw_counts(ax, table, tick_labels, unit_name, norm)
            n_mice = (sessions["phase"].eq(phase) & sessions["state"].eq(state)).sum()
            ax.set_title(f"{phase}: {state}\n{n_mice} mice, {int(table.sum()):,} transitions", fontsize=9)
    fig.colorbar(image, ax=axes, shrink=0.6, label="number of transitions (log scale; grey = 0)")
    fig.suptitle(title)
    save_figure(fig, save_name)
    plt.show()
    return fig


# ============================== run ==============================

OUT_DIR.mkdir(exist_ok=True)
levels = {
    # level: (sessions, tick labels, unit name, file tag)
    "micro-motifs": (read_motif_sessions(), [str(m) for m in range(N_MOTIFS)], "motif", "motifs"),
    "modules": (read_module_sessions(), ["NM"] + [str(m) for m in MODULES], "module", "modules"),
}

for level, (sessions, tick_labels, unit_name, tag) in levels.items():
    print(f"{level}: {sessions['mouse'].nunique()} mice, {len(sessions)} sessions")
    all_counts = np.sum(list(sessions["counts"]), axis=0)
    pd.DataFrame(all_counts, index=tick_labels, columns=tick_labels).to_csv(
        OUT_DIR / f"transition_counts_{tag}_all.csv")
    unit_description = "run-level transitions" if level == "micro-motifs" else "transitions between consecutive excursions"
    plot_all_counts(all_counts, tick_labels, unit_name,
                    f"{level}: {unit_description}, all sessions",
                    save_name=f"transition_counts_{tag}_all.pdf")
    plot_counts_by_group(sessions, tick_labels, unit_name,
                         f"{level}: {unit_description}, by phase and metabolic state",
                         save_name=f"transition_counts_{tag}_by_group.pdf")
