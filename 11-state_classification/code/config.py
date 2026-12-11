# reticulate::use_condaenv(condaenv = 'shmoseq', required = T)
"""
config.py — single control panel for the shMoSeq (state_moseq) analysis.

EVERYTHING that changes between a quick test run and the real run lives here.
No script under code/ hard-codes a path, a downsampling factor, or a save
location; they all import from this file. To go from the downsized test to the
full run you flip ONE switch (`TEST_MODE = False`) and, if desired, adjust the
REAL_* blocks below. You should never need to edit the "work code"
(shmoseq_common.py or the numbered scripts) to do that.

How the scripts use this file: each numbered script does `import config as C`
and then refers to `C.SOMETHING`. So a value defined here as `FPS = 25` is read
elsewhere as `C.FPS`. Change it once here and it changes everywhere.

Usable both as a script (python 02_preprocess_shmoseq.py ...) and interactively
in an IPython/Jupyter session — see REPO_ROOT handling below.
"""

# `os` is Python's standard library for filesystem paths (joining folders,
# making directories, etc.). We use it throughout to build absolute paths.
import os

# ---------------------------------------------------------------------------
# 0. Repo root (works as a script or in an interactive session)
# ---------------------------------------------------------------------------
# We need the absolute path to the top of the git repo so every other path can
# be built relative to it (and nothing is hard-coded to one machine).
try:
    # When run as a script, `__file__` is the path to THIS file. We take its
    # folder (code/) and go up three levels: code/ -> 11-hidden_markov/ ->
    # analysis/ -> <repo root>. `normpath` tidies the ".." pieces into a clean
    # absolute path.
    _HERE = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.normpath(os.path.join(_HERE, "..", "..", ".."))
except NameError:
    # In a bare interactive session `__file__` may be undefined. In that case
    # set the repo root by hand here (edit this to match your machine).
    REPO_ROOT = "C:/Users/NeuroAdmin/GreggLab Dropbox/Jared Emery/BehaviorCartography/Jared/claude-foraging-grammar"

# The folder for this specific analysis (everything we read/write lives under it
# except the shared micro-motif labels, which come from analysis 03).
ANALYSIS_DIR = os.path.join(REPO_ROOT, "analysis", "11-hidden_markov")

# ---------------------------------------------------------------------------
# 1. Input data
# ---------------------------------------------------------------------------
# Folder holding the per-session micro-motif label files produced by analysis
# 03. Each file is a pickled dict; the entry we want is a 1-D int8 array with
# one micro-motif label per video frame, and -1 marking invalid frames.
MM_LABELS_ROOT = os.path.join(
    REPO_ROOT, "analysis", "03-micro_motifs", "data", "MM_cluster_labels", "3-frame"
)

# The metabolic-state subfolders that currently exist under MM_LABELS_ROOT.
# NOTE (2026-07-06): the first pass POOLS all of these together; there is no
# metabolic breakdown yet. The full session -> metabolic-state mapping lives in
# a metadata file the user holds (location TBD) and is only needed for the
# deferred metabolic step.
LABEL_STATE_DIRS = ["24hr_fast", "72hr_fast", "refed"]

# Inside each pickled dict, keys are candidate k-means solutions (numbers of
# clusters). We want the k=21 solution, so we select the entry whose key == 21.
K_MM_KEY = 21

# Size of the micro-motif vocabulary: labels run 0..20, i.e. 21 distinct motifs.
N_SYLLABLES = 21

# Frame rate of the label sequences, in frames per second. This is the true
# acquisition rate of the micro-motif data (confirmed 25 fps, 2026-07-13). It
# converts frame counts <-> seconds everywhere (segment lengths, state
# durations, MI lag axis, and the kappa/duration interpretation).
FPS = 25

# ---------------------------------------------------------------------------
# 2. THE master switch
# ---------------------------------------------------------------------------
# True  -> greatly downsized smoke test; outputs go to results/local_only/test
# False -> the real run; outputs go to results/local_only/full
# Everything downstream (how much data is loaded, how many Gibbs iterations,
# how many kappa/n_states/seed combinations, and WHERE results are written) is
# derived from this one boolean.
TEST_MODE = False

# ---------------------------------------------------------------------------
# 3. Save locations (temporary vs. real — both are git-ignored via **/local_only/)
# ---------------------------------------------------------------------------
# Root for anything that should never be committed to git. `.gitignore` ignores
# **/local_only/ and **/figures/, so nothing here is accidentally pushed.
_LOCAL_ONLY = os.path.join(ANALYSIS_DIR, "results", "local_only")

# Pick a subfolder based on the master switch so test and real outputs never
# overwrite each other and are easy to delete separately.
RESULTS_DIR = os.path.join(_LOCAL_ONLY, "test" if TEST_MODE else "full")

# Where draft figures are written (git-ignored via **/figures/).
FIGURE_DIR = os.path.join(ANALYSIS_DIR, "figures")

# File written by script 02 and read by every later script: the segmented +
# batched sequences plus bookkeeping. Preprocessing is SHARED across experiments
# (it doesn't depend on the model settings), so it always lives in RESULTS_DIR.
PREPROC_PATH = os.path.join(RESULTS_DIR, "preprocessed_sequences.p")

# --- Experiment isolation (optional) ---------------------------------------
# Controls WHERE fitted models + scan summaries are read/written, so you can
# choose between accumulating into an existing run or starting a clean one:
#   EXPERIMENT = None    -> models & summaries live directly in RESULTS_DIR (the
#                           default location). New fits ADD to whatever model
#                           files are already there -> reruns accumulate.
#   EXPERIMENT = "name"  -> isolate under RESULTS_DIR/experiments/<name>/ : a
#                           fresh models/ + summaries that neither see nor touch
#                           the default run's files. Use for a clean run (e.g. a
#                           different kappa) you don't want mixed in.
EXPERIMENT = None

if EXPERIMENT is None:
    SUMMARY_DIR = RESULTS_DIR
    MODELS_DIR = os.path.join(RESULTS_DIR, "models")
else:
    SUMMARY_DIR = os.path.join(RESULTS_DIR, "experiments", str(EXPERIMENT))
    MODELS_DIR = os.path.join(SUMMARY_DIR, "models")

# Create all of those folders now if they don't already exist, so no script has
# to worry about missing directories. `exist_ok=True` means "don't error if it's
# already there."
for _d in (RESULTS_DIR, FIGURE_DIR, SUMMARY_DIR, MODELS_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# 4. Preprocessing / downsampling knobs
# ---------------------------------------------------------------------------
# A run of invalid (-1) frames splits a session into separate valid "bouts".
# Bouts shorter than this many frames are thrown away (too short to be useful).
# 25 frames = ~1 second at 25 fps.
MIN_SEG_LEN = 25

# The next two knobs are how we downsample for the smoke test vs. use everything
# for the real run. They are the ONLY difference in what data gets loaded.
if TEST_MODE:
    # --- downsized: only a few sessions, each truncated in length ---
    # Load at most this many .pkl files from each metabolic-state folder.
    MAX_FILES_PER_STATE = 3
    # Keep only the first this-many frames of each session. 7500 / 25 = 5 min.
    MAX_FRAMES_PER_SESSION = 7500
else:
    # --- real run: use every file, full length ---
    MAX_FILES_PER_STATE = None      # None = no limit (all files)
    MAX_FRAMES_PER_SESSION = None   # None = no truncation (full session)

# ---------------------------------------------------------------------------
# 5. Batching (packs variable-length sequences into one array for JAX)
# ---------------------------------------------------------------------------
# state_moseq.batch() stacks sequences into a single padded array plus a mask.
# SEG_LENGTH = None means "use the longest sequence" so each bout stays whole.
# If padding efficiency (mask.mean()) drops below 0.75, lower this number.
SEG_LENGTH = 4000
# Frames of overlap between adjacent segments when a sequence is split; this is
# the state_moseq default and is not tied to fps.
SEG_OVERLAP = 30

# ---------------------------------------------------------------------------
# 6. Lagged mutual information (script 03)
# ---------------------------------------------------------------------------
# The MI diagnostic measures how far into the future a micro-motif still carries
# information, in real data vs. matched Markov chains. These knobs set how many
# time lags to test and over what range (in seconds).
if TEST_MODE:
    MI_NUM_LAGS = 15        # few lags -> fast
    MI_MIN_LAG_S = 0.2      # shortest lag tested (seconds)
    MI_MAX_LAG_S = 60       # longest lag tested (seconds)
else:
    MI_NUM_LAGS = 40                # denser sampling of lags
    MI_MIN_LAG_S = 1.0 / FPS        # one frame, in seconds
    MI_MAX_LAG_S = 300              # 5 minutes, per the reference tutorial

# ---------------------------------------------------------------------------
# 7. Model hyperparameters (state_moseq.hhmm_efficient)
# ---------------------------------------------------------------------------
# The values that are NOT swept follow the reference example_data_tutorial
# exactly. Only kappa (stickiness) and n_states are scanned/tuned.
EMISSION_BASE_SIGMA = 1.0          # prior spread on the shared baseline emissions
EMISSION_BIASES_SIGMA = 1.0        # prior spread on per-state emission deviations
TRANS_BETA = 1.0                   # base Dirichlet concentration on state transitions
EMISSION_GD_LR = 5e-3              # learning rate for the emission gradient-descent step
USE_EFFICIENT = True               # True -> hhmm_efficient; False -> hhmm_standard
PARALLEL = False                   # True uses parallel message passing (needs GPU/more RAM)

# Test vs. real settings for the fitting/scanning. In test mode everything is
# tiny so a full pass takes minutes, not hours.
if TEST_MODE:
    GIBBS_ITERS = 15               # Gibbs sampling iterations per model fit
    EMISSION_GD_ITERS = 100        # gradient-descent steps inside each Gibbs iter
    KAPPA_SCAN = [1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]   # coarse stickiness grid to scan
    NSTATES_SCAN = [3, 5, 10]          # small set of state counts to scan
    SCAN_SEEDS = [0, 1]            # few random seeds per setting
    DEFAULT_N_STATES = 25           # n_states used by the kappa scan / final fit
    DEFAULT_KAPPA = 1e4            # kappa used by the n_states scan / final fit
    FINAL_SEEDS = [0, 1, 2]        # seeds fit for the "final" model
else:
    GIBBS_ITERS = 50
    EMISSION_GD_ITERS = 1000       # reference tutorial value
    # Stickiness grid: the reference parameter_scan tutorial used this grid at
    # 30 fps; our data is 25 fps, so kappa->seconds differs slightly, but it is
    # still a reasonable starting range. It is extended lower because
    # micro-motifs may support shorter high-level states than MoSeq syllables.
    # The scan (script 04) picks the final value empirically, so the exact
    # numbers here are only a starting point.
    KAPPA_SCAN = [1e3, 3e3, 1e4, 3e4, 1e5, 1.78e5, 3.16e5, 5.62e5, 1e6, 1.78e6, 3.16e6]
    NSTATES_SCAN = list(range(9, 16))   # zoom: 9,10,...,15 (step 1, fills in evens)
    SCAN_SEEDS = list(range(20))        # target 20 seeds/n_states (05 skips seeds already saved)
    DEFAULT_N_STATES = 12          # used by 06/07/08. Chosen from the 05 scan as the
                                   # n_states with peak Rand REPRODUCIBILITY (not the
                                   # "effective count"). It is also the model's state ceiling.
    DEFAULT_KAPPA = 1e5            # placeholder; SET THIS FROM THE KAPPA SCAN (script 04)
    FINAL_SEEDS = list(range(10))

# In the scans, a high-level state occupying less than this fraction of frames
# is treated as effectively unused.
MIN_STATE_FREQUENCY = 0.02


# ---------------------------------------------------------------------------
# 8. Metabolic-state metadata (script 09 -- expression table for modeling)
# ---------------------------------------------------------------------------
# Per-session metadata CSVs live here (columns: Trial, Arena, Phase, ID, Sex,
# "Fasting state"). The FOLDER value in a session key selects which CSV to join.
METADATA_DIR = os.path.join(REPO_ROOT, "master_data", "raw", "meta_data")
FOLDER_TO_METADATA = {
    "24hr_fast": "foraging_metadata_24hr_fast.csv",
    "72hr_fast": "foraging_metadata_72hr_fast.csv",
    "refed":     "foraging_metadata_refed.csv",
}
# Map raw "Fasting state" strings -> (clean label, ordinal) using the CLAUDE.md
# ordering: Fed < 24hr fast < 72hr fast < 12hr refeed < 1 week refeed.
# Per-frame arena ZONE occupancy (script 09, state x zone table). Same folder
# layout as the label data; one CSV per session whose columns are binary zone
# flags (1 = mouse inside that zone; zones OVERLAP -- a frame can be 1 in
# several). The MM labels come from a CENTER-aligned 3-frame window, so a
# session's state array is 2 frames shorter than its zone CSV and state index i
# corresponds to zone row i+1 (script 09 applies this fixed alignment).
ZONE_OCCUPANCY_ROOT = os.path.join(
    REPO_ROOT, "analysis", "03-micro_motifs", "data", "zone_occupancy")

STATE_CANON = {
    "Fed":                       ("Fed", 1),
    "24hr fast":                 ("24hr fast", 2),
    "72hr fast":                 ("72hr fast", 3),
    "72hr fast + 12hr refeed":   ("12hr refeed", 4),
    "72hr fast + 1 week refeed": ("1 week refeed", 5),
}


def summary():
    """Print the active configuration.

    Called at the top of every script so that each run's log clearly records
    which mode and settings produced the outputs. Prints only; changes nothing.
    """
    print("=" * 64)
    print(f"shMoSeq config   TEST_MODE = {TEST_MODE}")
    print(f"  results   -> {RESULTS_DIR}")
    print(f"  figures   -> {FIGURE_DIR}")
    print(f"  models    -> {MODELS_DIR}   (experiment={EXPERIMENT})")
    print(f"  states    -> {LABEL_STATE_DIRS}   (pooled, no metabolic split)")
    print(f"  fps={FPS}  n_syllables={N_SYLLABLES}  min_seg_len={MIN_SEG_LEN}")
    print(f"  files/state={MAX_FILES_PER_STATE}  max_frames/session={MAX_FRAMES_PER_SESSION}")
    print(f"  gibbs_iters={GIBBS_ITERS}  gd_iters={EMISSION_GD_ITERS}")
    print(f"  kappa_scan={KAPPA_SCAN}")
    print(f"  nstates_scan={NSTATES_SCAN}  seeds={SCAN_SEEDS}")
    print("=" * 64)
