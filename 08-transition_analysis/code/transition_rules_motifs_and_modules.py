# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)
"""
Do transition rules differ between fed and each other metabolic state, once each
mouse's own usage is accounted for? Run for micro-motifs and for modules.

Same test as transition_structure_shared_rules.py (kept unchanged as the reference
for results already reported), with two differences:
  - it also runs on modules;
  - the shared-rules fit is computed once per comparison instead of once per random
    split. The fit uses only each mouse's own totals and the transition totals over
    all mice of both groups, none of which depend on the state labels, so every
    split would give exactly the same fit. Only the sums into the two groups change.
    The results are therefore identical, and the run takes seconds to minutes.

Definitions
  Unit         micro-motif run, or module.
               Micro-motifs: consecutive frames with the same label are collapsed into
               one run, so a motif never follows itself; invalid frames (-1) break the
               sequence and no transition is counted into or out of them.
               Modules: one token per excursion (0 = non-modular, NM; 1-39 = the 39
               canonical modules); each session is one sequence; a module may follow
               itself.
  Count table  for one mouse in one phase: row = previous unit, column = next unit,
               entry = number of times that transition occurred.
  Usage        a mouse's row totals (how often it leaves each unit) and column totals
               (how often it enters each unit).
  Rules        the odds ratios of the table: for previous units a, b and next units c, d,
               (count a->c * count b->d) / (count a->d * count b->c). Changing usage
               (rescaling rows or columns) leaves every odds ratio unchanged.

Null hypothesis
  Fed mice and mice of the compared state share the same rules; every mouse keeps its
  own usage.

Method, for one level (motifs or modules), one phase, fed vs one other state
  1. Shared-rules fit (log-linear model, iterative proportional fitting). Predicted
     tables for every mouse of both groups that (a) have each mouse's own row and
     column totals, (b) add up over all mice to the observed total of every transition,
     and (c) share the same odds ratios. Repeatedly rescale each mouse's rows to its row
     totals, its columns to its column totals, then every transition (equally in all
     mice) to its total, until the largest mismatch in any mouse's row or column total
     is below TOLERANCE counts, or MAX_ITERATIONS cycles have run.
  2. Expected group tables: sums of the predicted tables of each group's mice.
  3. Statistic: likelihood-ratio deviance, 2 * sum over transitions and both groups of
     observed * log(observed / expected).
  4. Cells: Pearson residual of the other state, (observed - expected) / sqrt(expected).
     z > 0: the other state makes the transition more often than fed, given usage
     (the two groups' departures are equal and opposite in every cell).
  5. Null: state labels reassigned at random to whole mice (same group sizes), steps 2-4
     recomputed from the same fit, N_SPLITS times. p = share of splits at least as
     extreme as observed, counting the observed value itself (cells: |z|, two-tailed;
     splits in which the cell has no expected count are left out).
  6. Benjamini-Hochberg correction within each level: deviance p across the 8
     comparisons; cell p across all tested cells of the 8 comparisons. A cell is tested
     if the other state's expected count is at least MIN_EXPECTED.

Caution for modules: mice have few transitions each (median 27, over 40 x 40 possible),
so each mouse's usage uses up most of its information, the fit converges slowly (the
best fit has some predicted counts at zero), and the test has little power. The error
rate of the test has been checked by simulation for micro-motifs only.

Runs top to bottom, as a script or chunk by chunk. Requires numpy, pandas, matplotlib.
"""
import pickle
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Embed fonts as TrueType in saved PDFs, so text stays editable (e.g. in Illustrator)
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


# ============================== settings ==============================

N_SPLITS = 10000       # random reassignments of state labels per comparison
MIN_EXPECTED = 5       # cells with fewer expected transitions (other state) are not tested
ALPHA = 0.05           # significance level for marking cells in the figure
SEED = 0

# Shared-rules fit: stop when the largest mismatch in any mouse's row or column total is
# below TOLERANCE counts, or after MAX_ITERATIONS cycles, whichever comes first.
# Micro-motifs converge within about 100 cycles. Modules converge slowly: about 0.6 s per
# 1000 cycles per comparison; 1000 cycles leave a mismatch of about 0.003 counts and
# change the deviance by about 0.01% relative to 10000 cycles.
TOLERANCE = 1e-6
MAX_ITERATIONS = {"micro-motifs": 1000, "modules": 1000}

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

# raw metabolic-state strings in the metadata -> short labels
STATES = {"Fed": "Fed", "24hr fast": "24h fast", "72hr fast": "72h fast",
          "72hr fast + 12hr refeed": "12h refed", "72hr fast + 1 week refeed": "1wk refed"}
OTHER_STATES = ["24h fast", "72h fast", "12h refed", "1wk refed"]   # each compared with fed
# Mice excluded by the team, as "ID_Sex_raw metabolic state" (e.g. "11_Male_72hr fast").
# Both are already absent from the module file; they are removed here from the micro-motifs.
EXCLUDED_MICE = ["11_Male_72hr fast", "3_Male_Fed"]
# the micro-motif label folders are experiment batches (not states); each has its own metadata file
BATCH_METADATA = {"24hr_fast": "foraging_metadata_24hr_fast.csv",
                  "72hr_fast": "foraging_metadata_72hr_fast.csv",
                  "refed": "foraging_metadata_refed.csv"}


# ============================== reading data ==============================
# Both readers return a table with one row per session (one mouse in one phase):
#   state, phase : the session's metabolic state and phase
#   counts       : square array; counts[i, j] = number of times unit i was followed by unit j

def first_number(text):
    """'Trial     12' -> 12"""
    return int(re.search(r"\d+", str(text)).group())


def read_session_metadata():
    """Dictionary (batch, trial, arena) -> (metabolic state, phase, mouse), one entry per session.
    mouse = "ID_Sex_raw metabolic state", the same name format as EXCLUDED_MICE."""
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
    """21 x 21 counts of (previous run's motif, next run's motif) for one session.

    Example: frame labels   5 5 5 2 2 -1 -1 2 7 7
             run labels     5     2    -1    2 7
             transitions    5->2, 2->7      (2->-1 and -1->2 are not counted)
    """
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
    """sequence_data.csv has one row per excursion: 'file' = session, 'seq' = order within
    the session, 'cluster' = DeepFeats cluster. The first column is a text label
    containing 'Phase=...;State=...;' for the session."""
    excursions = pd.read_csv(MODULE_CSV)
    fields = excursions.iloc[:, 0].str.extract(r"Mouse=([^;]+);.*?Phase=([^;]+);State=([^;]+);Sex=([^;]+);")
    excursions["mouse"] = fields[0] + "_" + fields[3] + "_" + fields[2]   # same format as EXCLUDED_MICE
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


# ============================== the comparison ==============================

def safe_ratio(numerator, denominator):
    """numerator / denominator, with 0 wherever the denominator is 0."""
    return np.divide(numerator, denominator, out=np.zeros(np.shape(numerator)), where=denominator > 0)


def fit_shared_rules(session_tables, max_iterations, tolerance=TOLERANCE):
    """Step 1: predicted count tables under shared rules, each mouse at its own usage.

    session_tables : array (number of mice, units, units) of observed counts
    Returns (predicted tables of the same shape, number of cycles run, largest remaining
    mismatch in any mouse's row or column total, in counts).
    """
    row_totals = session_tables.sum(axis=2)          # (mice, units): transitions leaving each unit, per mouse
    column_totals = session_tables.sum(axis=1)       # (mice, units): transitions entering each unit, per mouse
    transition_totals = session_tables.sum(axis=0)   # (units, units): each transition's count over all mice

    # start: every transition made by anyone gets weight 1 in every mouse; others stay 0
    predicted = np.broadcast_to(transition_totals > 0, session_tables.shape).astype(float)
    for cycle in range(1, max_iterations + 1):
        # each mouse's rows to its row totals, then its columns to its column totals
        predicted *= safe_ratio(row_totals, predicted.sum(axis=2))[:, :, None]
        predicted *= safe_ratio(column_totals, predicted.sum(axis=1))[:, None, :]
        # every transition, summed over mice, to its observed total. The same factor is
        # applied to all mice, so this changes the shared rules, not anyone's usage.
        predicted *= safe_ratio(transition_totals, predicted.sum(axis=0))[None, :, :]
        mismatch = max(np.abs(predicted.sum(axis=2) - row_totals).max(),
                       np.abs(predicted.sum(axis=1) - column_totals).max())
        if mismatch < tolerance:
            break
    return predicted, cycle, mismatch


def deviance_part(observed, expected):
    """2 * sum of observed * log(observed / expected); cells with observed = 0 add nothing."""
    made = observed > 0
    return 2 * np.sum(observed[made] * np.log(observed[made] / expected[made]))


def group_statistics(observed_tables, predicted_tables, is_other):
    """Steps 2-4 for one assignment of mice to groups.

    observed_tables, predicted_tables : arrays (mice, units, units)
    is_other : boolean array, one entry per mouse, True = mouse belongs to the other state
    Returns a dict with the deviance, the four group tables and the other state's z.
    """
    fed_observed, fed_expected = observed_tables[~is_other].sum(axis=0), predicted_tables[~is_other].sum(axis=0)
    other_observed, other_expected = observed_tables[is_other].sum(axis=0), predicted_tables[is_other].sum(axis=0)
    deviance = deviance_part(fed_observed, fed_expected) + deviance_part(other_observed, other_expected)
    other_z = np.full(other_observed.shape, np.nan)
    has_expected = other_expected > 0
    other_z[has_expected] = ((other_observed[has_expected] - other_expected[has_expected])
                             / np.sqrt(other_expected[has_expected]))
    return dict(deviance=deviance, fed_observed=fed_observed, fed_expected=fed_expected,
                other_observed=other_observed, other_expected=other_expected, other_z=other_z)


def test_comparison(fed_sessions, other_sessions, n_splits, max_iterations, rng, label):
    """Steps 1-5: one fit, the observed statistics, and n_splits random reassignments.

    Returns the observed result (dict from group_statistics), the deviance of every split,
    |z| of every cell in every split (array n_splits x units x units), and the fit's
    number of cycles and remaining mismatch.
    """
    observed_tables = np.concatenate([fed_sessions, other_sessions]).astype(float)
    predicted_tables, cycles, mismatch = fit_shared_rules(observed_tables, max_iterations)
    observed_is_other = np.r_[np.zeros(len(fed_sessions), bool), np.ones(len(other_sessions), bool)]
    observed = group_statistics(observed_tables, predicted_tables, observed_is_other)

    n_units = observed_tables.shape[1]
    null_deviance = np.empty(n_splits)
    null_abs_z = np.empty((n_splits, n_units, n_units))
    start = time.time()
    for split in range(n_splits):
        # random reassignment: shuffle the labels, keeping the number of mice per group
        result = group_statistics(observed_tables, predicted_tables, rng.permutation(observed_is_other))
        null_deviance[split] = result["deviance"]
        null_abs_z[split] = np.abs(result["other_z"])
    print(f"  {label}: fit {cycles} cycles (mismatch {mismatch:.1g} counts), "
          f"{n_splits} splits in {time.time() - start:.0f} s")
    return observed, null_deviance, null_abs_z, cycles, mismatch


def permutation_p(null_values, observed_value):
    """Share of null values >= observed, counting the observed value as one of them."""
    return (1 + (null_values >= observed_value).sum()) / (1 + len(null_values))


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg adjusted p-values."""
    p_values = np.asarray(p_values, float)
    order = np.argsort(p_values)
    scaled = p_values[order] * len(p_values) / np.arange(1, len(p_values) + 1)
    adjusted = np.empty(len(p_values))
    adjusted[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1)
    return adjusted


def run_level(sessions, level, rng):
    """All 8 comparisons (2 phases x 4 states vs fed) for one level.
    Returns the comparison table, the cell table and the null deviances per comparison."""
    aggregate_rows, cell_rows, null_deviances = [], [], {}
    for phase in ["Exploration", "Foraging"]:
        # all fed sessions of this phase, stacked into one array (mice, units, units)
        fed_sessions = np.stack(sessions.query("phase == @phase and state == 'Fed'")["counts"])
        for state in OTHER_STATES:
            other_sessions = np.stack(sessions.query("phase == @phase and state == @state")["counts"])
            label = f"{phase} | {state}"
            observed, null_deviance, null_abs_z, cycles, mismatch = test_comparison(
                fed_sessions, other_sessions, N_SPLITS, MAX_ITERATIONS[level], rng, f"{level}, {label}")
            null_deviances[label] = null_deviance

            aggregate_rows.append(dict(
                level=level, phase=phase, state=state, n_fed=len(fed_sessions), n_other=len(other_sessions),
                fed_transitions=observed["fed_observed"].sum(),
                other_transitions=observed["other_observed"].sum(),
                fit_cycles=cycles, fit_mismatch_counts=mismatch,
                deviance=observed["deviance"],
                # with finite data the deviance is above 0 even without real differences,
                # so the size of the effect is measured relative to the splits
                deviance_null_mean=null_deviance.mean(),
                deviance_excess=observed["deviance"] - null_deviance.mean(),
                p_deviance=permutation_p(null_deviance, observed["deviance"])))

            # cells with enough expected transitions in the other state
            for prev_unit, next_unit in zip(*np.nonzero(observed["other_expected"] >= MIN_EXPECTED)):
                cell = (prev_unit, next_unit)
                cell_null = null_abs_z[:, prev_unit, next_unit]
                cell_null = cell_null[~np.isnan(cell_null)]          # splits where the cell had an expected count
                cell_rows.append(dict(
                    level=level, phase=phase, state=state, prev_unit=prev_unit, next_unit=next_unit,
                    fed_observed=observed["fed_observed"][cell],      # fed's count in this cell
                    fed_expected=observed["fed_expected"][cell],      # predicted for fed by the shared rules
                    other_observed=observed["other_observed"][cell],  # other state's count in this cell
                    other_expected=observed["other_expected"][cell],  # predicted for the other state
                    z=observed["other_z"][cell],                      # (observed - expected) / sqrt(expected)
                    n_splits_compared=len(cell_null),
                    p=permutation_p(cell_null, abs(observed["other_z"][cell]))))   # two-tailed via |z|

    aggregate, cells = pd.DataFrame(aggregate_rows), pd.DataFrame(cell_rows)
    # Benjamini-Hochberg within this level: over the 8 comparisons, and over all tested cells
    aggregate["p_deviance_BH"] = benjamini_hochberg(aggregate["p_deviance"])
    cells["p_BH"] = benjamini_hochberg(cells["p"])
    return aggregate, cells, null_deviances


# ============================== run ==============================

rng = np.random.default_rng(SEED)
sessions_by_level = {"micro-motifs": read_motif_sessions(), "modules": read_module_sessions()}
FILE_TAG = {"micro-motifs": "motifs", "modules": "modules"}   # used in output file names

results = {}            # level -> (aggregate, cells, null deviances)
OUT_DIR.mkdir(exist_ok=True)
for level, sessions in sessions_by_level.items():
    aggregate, cells, null_deviances = run_level(sessions, level, rng)
    results[level] = (aggregate, cells, null_deviances)
    print(aggregate.drop(columns="level").round(4).to_string())
    tag = FILE_TAG[level]
    aggregate.to_csv(OUT_DIR / f"transition_rules_{tag}_aggregate.csv", index=False)
    cells.to_csv(OUT_DIR / f"transition_rules_{tag}_cells.csv", index=False)
    pd.DataFrame(null_deviances).to_csv(OUT_DIR / f"transition_rules_{tag}_null.csv", index=False)
print("saved to", OUT_DIR)


# ============================== plotting ==============================

def save_figure(fig, save_name):
    """Save fig as a PDF in the results folder, unless save_name is None."""
    if save_name is not None:
        path = (OUT_DIR / save_name).with_suffix(".pdf")
        fig.savefig(path)
        print("saved", path)


def plot_deviance_null(aggregate, null_deviances, level, save_name=None):
    """One panel per comparison: deviance in the random splits (grey) and observed (red).
    save_name: PDF file name in the results folder, or None to only show the figure."""
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), constrained_layout=True)
    for ax, (_, row) in zip(axes.flat, aggregate.iterrows()):
        values = null_deviances[f"{row['phase']} | {row['state']}"]
        low, high = min(values.min(), row["deviance"]), max(values.max(), row["deviance"])
        pad = 0.05 * (high - low)
        ax.hist(values, bins=np.linspace(low - pad, high + pad, 60), color="grey")
        ax.axvline(row["deviance"], color="red")
        ax.set_title(f"{row['phase']}: fed vs {row['state']}\n"
                     f"p (BH-corrected) = {row['p_deviance_BH']:.4f}", fontsize=9)
        ax.set_xlabel("deviance from shared rules")
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))     # few x ticks, so labels don't collide
    fig.suptitle(f"{level}: difference in transition rules from fed, random splits (grey) vs observed (red)")
    save_figure(fig, save_name)
    plt.show()
    return fig


for level, (aggregate, cells, null_deviances) in results.items():
    plot_deviance_null(aggregate, null_deviances, level,
                       save_name=f"transition_rules_{FILE_TAG[level]}_null.pdf")


# ============================== cell-wise results ==============================
# A cell counts as significant if its BH-corrected p (over all tested cells of the 8
# comparisons of its level) is below ALPHA.

def summarize_cells(cells, alpha=ALPHA):
    """Per comparison: number of cells tested, significant, and significant more/less often than predicted."""
    cells = cells.assign(significant=cells["p_BH"] < alpha)
    summary = cells.groupby(["phase", "state"], sort=False).agg(
        tested=("significant", "size"),
        significant=("significant", "sum"),
        more_than_predicted=("z", lambda z: ((z > 0) & cells.loc[z.index, "significant"]).sum()),
        less_than_predicted=("z", lambda z: ((z < 0) & cells.loc[z.index, "significant"]).sum()))
    return summary.reset_index()


def plot_cell_z(cells, n_units, level, alpha=ALPHA, save_name=None):
    """One heatmap per comparison: z of each tested cell (other state).

    Rows = previous unit, columns = next unit (modules: 0 = NM). Red: the other state
    makes the transition more often than the shared rules predict at its usage (and fed
    less often); blue: the reverse. Grey: not tested. A black dot marks cells with
    BH-corrected p < alpha. The colour scale is the same in all panels and stops at the
    95th percentile of |z| (larger values show at full colour).
    save_name: PDF file name in the results folder, or None to only show the figure.
    """
    limit = np.nanpercentile(np.abs(cells["z"]), 95)
    unit_name = "motif" if level == "micro-motifs" else "module (0 = NM)"
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5), constrained_layout=True)
    for ax, ((phase, state), group) in zip(axes.flat, cells.groupby(["phase", "state"], sort=False)):
        z_table = np.full((n_units, n_units), np.nan)            # NaN = not tested (drawn grey)
        z_table[group["prev_unit"], group["next_unit"]] = group["z"]
        ax.set_facecolor("lightgrey")
        image = ax.imshow(z_table, cmap="RdBu_r", vmin=-limit, vmax=limit)
        marked = group[group["p_BH"] < alpha]
        ax.scatter(marked["next_unit"], marked["prev_unit"], s=10, color="black",
                   edgecolors="white", linewidths=0.6)   # white rim keeps dots visible on dark cells
        ax.set_title(f"{phase}: fed vs {state}\n{len(marked)} of {len(group)} tested cells significant", fontsize=9)
        ax.set_xlabel(f"next {unit_name}")
        ax.set_ylabel(f"previous {unit_name}")
        ax.set_xticks(range(0, n_units, 5))
        ax.set_yticks(range(0, n_units, 5))
    fig.colorbar(image, ax=axes, shrink=0.6, label="z = (observed - expected) / sqrt(expected), clipped")
    fig.suptitle(f"{level}: transitions departing from the rules shared with fed, at each state's usage "
                 f"(dots: BH p < {alpha:.2f})")
    save_figure(fig, save_name)
    plt.show()
    return fig


N_UNITS = {"micro-motifs": N_MOTIFS, "modules": N_MODULE_TOKENS}
for level, (aggregate, cells, null_deviances) in results.items():
    tag = FILE_TAG[level]
    cell_summary = summarize_cells(cells)
    print(f"\n{level}: cells where the other state departs from the shared rules (BH p < {ALPHA})")
    print(cell_summary.to_string(index=False))
    cell_summary.to_csv(OUT_DIR / f"transition_rules_{tag}_cells_summary.csv", index=False)
    significant_cells = cells[cells["p_BH"] < ALPHA].sort_values(["phase", "state", "z"])
    print(f"\n{level}: significant cells (prev -> next unit), sorted by z within each comparison")
    print(significant_cells[["phase", "state", "prev_unit", "next_unit", "other_observed",
                             "other_expected", "z", "p_BH"]].round(3).to_string(index=False))
    plot_cell_z(cells, N_UNITS[level], level, save_name=f"transition_rules_{tag}_cells_z.pdf")
