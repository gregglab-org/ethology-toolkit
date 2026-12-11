"""
motif_data.py -- how OUR files are found, read and named. Edit this file for other file layouts or
metadata; the motif scripts read and write session files only through these functions.

Input: corrected tracks from 01-tracenet/code/tracenet_inference.py,
    <tracks folder>/<experiment>/<video> coordinates.pkl     (frames x keypoints x 2, pixels)
Output motif labels, one file per session:
    <labels folder>/<experiment>/Trial <t> arena <a>.pkl
Metadata (for count tables), one CSV per experiment:
    <metadata folder>/foraging_metadata_<experiment>.csv
    columns Trial ("Trial     1"), Arena ("Arena 1"), ID, Phase, Sex, Fasting state, ...

Adapted from the file handling in the lab's original pose_clustering.py.
"""

import os
import re
import pickle as pkl
import numpy as np
import pandas as pd


def list_track_files(tracks_folder):
    """All corrected track files: <experiment>/<file>."""
    files = []
    for exp in sorted(os.listdir(tracks_folder)):
        exp_path = os.path.join(tracks_folder, exp)
        if os.path.isdir(exp_path):
            files += [os.path.join(exp_path, f) for f in sorted(os.listdir(exp_path)) if f.endswith('.pkl')]
    return files


def read_tracks(track_file):
    """Corrected tracks as float32 (frames x keypoints x 2)."""
    with open(track_file, 'rb') as f:
        return pkl.load(f).astype(np.float32)


def trial_arena(name):
    """(trial, arena) from a name like 'Trial     1 arena1 coordinates.pkl'."""
    match = re.search(r"trial\s*(\d+)\s*arena\s*(\d+)", name, re.IGNORECASE)
    if match is None:
        raise ValueError(f'No trial and arena in the name {name}')
    return int(match.group(1)), int(match.group(2))


def label_path(track_file, labels_folder):
    """Where the motif labels of a session are saved (the original's naming)."""
    exp = os.path.basename(os.path.dirname(track_file))
    trial, arena = trial_arena(os.path.basename(track_file))
    return os.path.join(labels_folder, exp, f'Trial {trial} arena {arena}.pkl')


def list_label_files(labels_folder):
    """All saved label files: <experiment>/<file>."""
    return list_track_files(labels_folder)


def session_metadata(label_file, metadata_folder, _cache={}):
    """
    The columns that describe a session in the count tables, e.g. {'Mouse ID': 41.0, 'Phase':
    'Exploration', 'Sex': 'Male', 'Fasting state': '24hr fast'}, or None if the session has no
    metadata row (it is then left out of the count tables).
    """
    exp = os.path.basename(os.path.dirname(label_file))
    meta_file = os.path.join(metadata_folder, f'foraging_metadata_{exp}.csv')
    if not os.path.exists(meta_file):
        return None
    if meta_file not in _cache:
        table = pd.read_csv(meta_file)
        trials = [int(t.split(' ')[-1]) for t in table['Trial']]
        arenas = [int(a.split(' ')[-1]) for a in table['Arena']]
        _cache[meta_file] = {(t, a): table.loc[i].to_dict() for i, (t, a) in enumerate(zip(trials, arenas))}
    meta = _cache[meta_file].get(trial_arena(os.path.basename(label_file)))
    if meta is None:
        return None
    return {'Mouse ID': meta['ID'], 'Phase': meta['Phase'], 'Sex': meta['Sex'],
            'Fasting state': meta['Fasting state']}
