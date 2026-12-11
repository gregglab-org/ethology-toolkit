"""
tracenet_data.py -- how OUR raw vision tracks are found and read. Edit this file for other
file layouts; nothing else in TRACE-net reads files.

Our layout is the output of 00-vision/code/inference.py:
    <folder>/<experiment>/<video>/xy_coordinates.pkl   (frames x keypoints x 2, pixels)
                                  confidence.pkl       (frames x keypoints)
Corrected tracks (tracenet_inference.py) are written as
    <results folder>/<experiment>/<video> coordinates.pkl   (frames x keypoints x 2, pixels, float16)

Adapted from the folder listing and file reading at the top of the lab's original
pointnet_training.py and in read_trial_data().
"""

import os
import pickle as pkl
import numpy as np


def list_sessions(raw_tracking_folder):
    """All session folders with results. (Some folders exist but are empty: skipped.)"""
    sessions = []
    for exp in sorted(os.listdir(raw_tracking_folder)):
        exp_path = os.path.join(raw_tracking_folder, exp)
        for trial in sorted(os.listdir(exp_path)):
            path = os.path.join(exp_path, trial)
            if len(os.listdir(path)) > 0:
                sessions.append(path)
    return sessions


def read_tracks(session):
    """Returns coordinates (float32, frames x keypoints x 2) and confidence (frames x keypoints)."""
    with open(os.path.join(session, 'xy_coordinates.pkl'), 'rb') as f:
        xy = pkl.load(f).astype(np.float32)
    with open(os.path.join(session, 'confidence.pkl'), 'rb') as f:
        confidence = pkl.load(f)
    return xy, confidence


def output_path(session, raw_tracking_folder, results_folder):
    """Where the corrected tracks of a session are saved (the original's naming)."""
    rel = os.path.relpath(session, raw_tracking_folder)          # <experiment>/<video>
    return os.path.join(results_folder, rel + ' coordinates.pkl')
