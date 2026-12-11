"""
motif_settings.py -- everything in the motif features that depends on the keypoint set. Edit this file
to adapt the features to another skeleton; motif_features.py takes its values from here.

Keypoints are read from config.yaml at the top of the repository (shared with 00-vision and
01-tracenet). Everything below refers to keypoints BY NAME.

The defaults reproduce the lab's original pose_clustering.py, where these were written in as indices:
the first 12 of 14 points used; ears, body sides and hips as mirror pairs; the rest midline.
"""

import os
import yaml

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
        raise ValueError(f"'{name}' (motif_settings.py) is not a keypoint in {CONFIG_FILE}")
    return _index[name]

# ======================================================================
# Points used
# ======================================================================

# Points left out of the features: ones that move freely relative to the body or are often
# unreliable. Ours: the two distal tail points.
EXCLUDED_POINTS = ['tail_center', 'tail_tip']

for n in EXCLUDED_POINTS:
    idx(n)
USED_POINTS = [i for i, n in enumerate(KEYPOINT_NAMES) if n not in EXCLUDED_POINTS]

# ======================================================================
# Mirror pairs
# ======================================================================

# Pairs of points that swap places in a mirror image (left ear <-> right ear, ...). Points not in a
# pair are midline points, which a mirror image leaves in place. From config.yaml's mirror_pairs
# (a list of [left, right] names) if given, otherwise from the names: every name containing 'left'
# is paired with the same name with 'right' (the rule used in 00-vision and 01-tracenet).
# Which point of a pair is called left does not matter. Pairs whose two points are both excluded
# are dropped; excluding only one point of a pair is an error (motif_features.feature_groups).
if 'mirror_pairs' in config:
    _pairs = [(idx(a), idx(b)) for a, b in config['mirror_pairs']]
else:
    _pairs = [(i, _index[n.replace('left', 'right')]) for i, n in enumerate(KEYPOINT_NAMES)
              if 'left' in n and n.replace('left', 'right') in _index]
for a, b in _pairs:
    if (a in USED_POINTS) != (b in USED_POINTS):
        raise ValueError(f'Mirror pair {KEYPOINT_NAMES[a]}/{KEYPOINT_NAMES[b]}: exclude both points or neither '
                         f'(EXCLUDED_POINTS in motif_settings.py)')
MIRROR_PAIRS = [(a, b) for a, b in _pairs if a in USED_POINTS]

# ======================================================================
# Window
# ======================================================================

# Frames per window (odd). 3 frames = 120 ms at 25 frames/s. At another frame rate, choose the odd
# number of frames closest to the same duration (or resample the tracks). Features per window:
# (W n)(W n - 1)/2 for n points used (630 for ours); this grows quickly with W.
WINDOW_FRAMES = 3


def summary():
    pairs = ', '.join(f'{KEYPOINT_NAMES[a]}/{KEYPOINT_NAMES[b]}' for a, b in MIRROR_PAIRS)
    paired = {p for pair in MIRROR_PAIRS for p in pair}
    mid = ', '.join(KEYPOINT_NAMES[i] for i in USED_POINTS if i not in paired)
    n = len(USED_POINTS) * WINDOW_FRAMES
    return (f'{len(USED_POINTS)} of {N_KEYPOINTS} points used; mirror pairs: {pairs or "none"}; '
            f'midline: {mid}; {WINDOW_FRAMES}-frame windows -> {n * (n - 1) // 2} features')
