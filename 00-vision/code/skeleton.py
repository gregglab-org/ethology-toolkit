"""
skeleton.py -- reads the keypoint set from config.yaml (the same format as the lab's
labelling app) and provides it to the rest of the code.

Edit config.yaml (top of the repository), not this file, for another animal or keypoint set:
  keypoints:   names, in the order of the label coordinates and the model outputs
  skeleton:    named lines to draw, each a list of keypoint names joined in order
  mirror_pairs (optional): pairs of names that swap places in a mirror image, e.g.
               - [ear_left, ear_right]
               If absent, pairs are found from the names: every name containing 'left'
               is paired with the same name with 'left' replaced by 'right'.

Provides:
  KEYPOINT_NAMES    list of names
  N_KEYPOINTS       how many
  LEFT_RIGHT_PAIRS  index pairs swapped by mirror-image augmentation
  SKELETON_LINES    dict: line name -> list of keypoint indices, for drawing

Used by the datasets (target maps, mirror augmentation), training and inference (number of
model outputs), and drawing. For our config this gives the same 14 points and the same
left/right pairs (2,3), (5,7), (8,10) as the original code.
"""

import os
import yaml

# Where the config is read from. Default: config.yaml at the top of the repository (shared by all
# stages). Can also be set with the environment variable KEYPOINT_CONFIG (e.g. the labelling app's file).
CONFIG_FILE = os.environ.get(
    'KEYPOINT_CONFIG',
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'config.yaml'))

with open(CONFIG_FILE) as f:
    config = yaml.safe_load(f)

KEYPOINT_NAMES = list(config['keypoints'])
N_KEYPOINTS = len(KEYPOINT_NAMES)
index = {name: i for i, name in enumerate(KEYPOINT_NAMES)}

if 'mirror_pairs' in config:
    LEFT_RIGHT_PAIRS = [(index[a], index[b]) for a, b in config['mirror_pairs']]
else:
    LEFT_RIGHT_PAIRS = [(index[name], index[name.replace('left', 'right')])
                        for name in KEYPOINT_NAMES
                        if 'left' in name and name.replace('left', 'right') in index]

SKELETON_LINES = {line: [index[name] for name in names]
                  for line, names in config.get('skeleton', {}).items()}
