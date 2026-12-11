"""
tracenet_settings.py -- everything in TRACE-net training that depends on the keypoint set
or on the size and frame rate of the data. Edit this file to adapt TRACE-net; the method
files (heuristic_cleaning.py, augmentation.py, tracenet_architecture.py, tracenet_training.py)
take their values from here.

Keypoints are read from config.yaml at the top of the repository (the labelling app's format,
shared with 00-vision). Everything below refers to keypoints BY NAME, so it keeps working if the
order changes; a name that is not in config.yaml stops with an error.

The defaults reproduce the lab's original pointnet_training.py exactly, where these values were
written into the code as indices (e.g. "the first 12 points", "[2] + [1]*11 + [0.65, 0.25]").
"""

import os
import numpy as np
import yaml

# ======================================================================
# Keypoints (from config.yaml)
# ======================================================================

CONFIG_FILE = os.environ.get(
    'KEYPOINT_CONFIG',
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'config.yaml'))

with open(CONFIG_FILE) as f:
    config = yaml.safe_load(f)

KEYPOINT_NAMES = list(config['keypoints'])
N_KEYPOINTS = len(KEYPOINT_NAMES)
_index = {name: i for i, name in enumerate(KEYPOINT_NAMES)}

def idx(name):
    if name not in _index:
        raise ValueError(f"'{name}' (tracenet_settings.py) is not a keypoint in {CONFIG_FILE}")
    return _index[name]

# Pairs that swap places in a mirror image: from config.yaml's mirror_pairs, or from the names
# (every name containing 'left' paired with the same name with 'right'), as in 00-vision.
if 'mirror_pairs' in config:
    LEFT_RIGHT_PAIRS = [(idx(a), idx(b)) for a, b in config['mirror_pairs']]
else:
    LEFT_RIGHT_PAIRS = [(i, _index[n.replace('left', 'right')]) for i, n in enumerate(KEYPOINT_NAMES)
                        if 'left' in n and n.replace('left', 'right') in _index]

# ======================================================================
# Roles of keypoints
# ======================================================================

# Points that move freely relative to the body or are often unreliable. They are left out of:
# the body's size (scales noise and loss), the limits on how many points augmentation may delete,
# triangle-orientation checks in cleaning; and they cannot vote against other points in cleaning.
# Ours: the two distal tail points (the original used "the first 12 points" as the core body).
FREE_POINTS = ['tail_center', 'tail_tip']

# The body's midline from front to back, without free points. Used to find the body axis when
# training examples are mirrored. (Original: indices 0, 1, 4, 6, 9, 11.)
SPINE = ['nose', 'head_center', 'neck', 'body_middle', 'hip_middle', 'tail_base']

CORE = [i for i, n in enumerate(KEYPOINT_NAMES) if n not in FREE_POINTS]
# For indexing arrays: a slice when the core points are one contiguous run (ours: the first 12),
# otherwise the list. (A slice reproduces the original's floating-point results exactly; a list gives
# the same values up to the last digit, because NumPy then sums in a different order.)
CORE_INDEX = slice(CORE[0], CORE[-1] + 1) if CORE == list(range(CORE[0], CORE[-1] + 1)) else CORE
SPINE_IDX = [idx(n) for n in SPINE]
for n in FREE_POINTS:
    idx(n)

# ======================================================================
# Loss
# ======================================================================

# Weight of each keypoint in the position loss (default 1). Original: [2] + [1]*11 + [0.65, 0.25].
PART_WEIGHTS = {'nose': 2, 'tail_center': 0.65, 'tail_tip': 0.25}

# Pairs of points whose distance should change only slowly (nearly rigid segments), in groups with
# a weight per group. Each group adds weight x mean squared frame-to-frame change of its distances.
# Original: hips and tail segments (weight 1) + ears (weight 5).
RIGID_PAIR_GROUPS = [
    ([('tail_base', 'hip_left'), ('tail_base', 'hip_right'),
      ('tail_base', 'tail_center'), ('tail_center', 'tail_tip')], 1),
    ([('ear_left', 'ear_right')], 5),
]

# Weight of each keypoint in the smooth-motion (acceleration) loss (default 1). Original: nose 0.25.
ACCEL_WEIGHTS = {'nose': 0.25}

# Position errors above this many VIDEO PIXELS are penalised linearly rather than quadratically
# (Huber loss), so a few bad targets don't dominate. Ours: 25 px, about half a mouse length.
# Scale with the animal's size in pixels.
HUBER_PX = 25

# ======================================================================
# Augmentation: which pairs of points get swapped (simulating identity errors)
# ======================================================================

# Relative chance of each pair being picked for a swap (default 1). Pairs the vision model really
# confuses are more likely. Original: left/right pairs and nose/tail base x3.
SWAP_PAIR_WEIGHTS = {('ear_left', 'ear_right'): 3, ('body_left', 'body_right'): 3,
                     ('hip_left', 'hip_right'): 3, ('nose', 'tail_base'): 3}
# Multipliers for every pair involving a point. Original: tail centre x1/3, tail tip x1/10.
SWAP_POINT_WEIGHTS = {'tail_center': 1/3, 'tail_tip': 1/10}

def swap_matrix():
    """Pairs and probabilities for permute_augmentation, built as in the original. Note: the
    original takes np.tril_indices(n, k=1), which also lists each point with itself (no effect)
    and each neighbouring pair twice; kept so the probabilities are the same."""
    C = np.ones((N_KEYPOINTS, N_KEYPOINTS))
    for (a, b), w in SWAP_PAIR_WEIGHTS.items():
        C[idx(a), idx(b)] = w
    for a, w in SWAP_POINT_WEIGHTS.items():
        C[:, idx(a)] = w
    iu, ju = np.tril_indices(N_KEYPOINTS, k=1)
    weights = C[iu, ju]
    return {'i': iu, 'j': ju, 'p': weights / weights.sum()}

# ======================================================================
# Heuristic cleaning
# ======================================================================

# A session is skipped if this point is confidently tracked in fewer than this many frames
# (the animal probably never came out). Ours: nose, 10,000 of ~45,000 frames (30 min at 25 frames/s).
# Scale with session length.
EMERGE_POINT = 'nose'
MIN_CONFIDENT_FRAMES = 10000

# Confidence thresholds (vision model peak heights, 0-1)
CLEAN_CONF = 0.35           # points below this are removed before cleaning
CLEAN_HIGH_CONF = 0.5       # only points above this are used to learn what normal looks like

# ======================================================================
# Model size and time window (frames)
# ======================================================================

MODEL_DIM = 768             # width of the network (original 768)
MAX_FRAMES = 32             # longest clip the time embedding is set up for
CONTEXT_FRAMES = (24, 32)   # training clips are 24 frames (75% of batches) or 32 frames;
CONTEXT_32_PROB = 0.25      # ~1-1.3 s at 25 frames/s. The network loses 3 frames at each end.
# At another frame rate, keep the time span, not the frame count (and MAX_FRAMES >= the longest clip).


def summary():
    """The settings as plain values, stored in each checkpoint."""
    return {'keypoint_names': KEYPOINT_NAMES, 'free_points': FREE_POINTS, 'spine': SPINE,
            'part_weights': PART_WEIGHTS, 'rigid_pair_groups': RIGID_PAIR_GROUPS,
            'accel_weights': ACCEL_WEIGHTS, 'huber_px': HUBER_PX,
            'swap_pair_weights': [[a, b, w] for (a, b), w in SWAP_PAIR_WEIGHTS.items()],
            'swap_point_weights': SWAP_POINT_WEIGHTS, 'model_dim': MODEL_DIM, 'max_frames': MAX_FRAMES}
