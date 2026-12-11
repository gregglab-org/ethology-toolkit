"""
partition.py -- split labelled frames into training, validation and test sets.

Splits by video, or by runs of consecutive labelled frames (as split_dict_by_chunks in
01-tracenet/benchmarking/weak_vision_models/vision_dataset.py did). The paper's models were trained on all labels.

Frames from the same run, or the same video, are strongly alike, so they must stay in the
same set: otherwise validation error looks better than it is. Splitting by video is the
stricter choice. If several videos show the same animal or session, an agent may want
to group by that instead: edit label_groups().

The split is saved to a file and reused, so the localizer and keypoint model (and later
runs, resumed runs and evaluation) all hold out the same frames.
"""

import json
import os
import random
from collections import Counter


def label_groups(keypoint_labels, split_by='video'):
    """Group id for every labelled frame. Frames with the same id always go to the same set.
    'video': everything from one video (key[:-1]).
    'run':   one run of consecutive labelled frames within a video."""
    groups = {}
    previous = None
    for key in keypoint_labels:
        video, frame = key[:-1], key[-1]
        if split_by == 'video':
            groups[key] = video
        elif split_by == 'run':
            # A new run starts when the video changes or a frame is skipped
            if previous is None or previous[:-1] != video or previous[-1] != frame - 1:
                run_id = video + (frame,)   # video + first frame of the run
            groups[key] = run_id
        else:
            raise ValueError("split_by must be 'video' or 'run'")
        previous = key
    return groups


def split_labels(keypoint_labels, val_fraction=0.1, test_fraction=0.1, split_by='video',
                 seed=0, split_file=None):
    """
    Returns three dicts (train, val, test) with the same entries and order as keypoint_labels.
    Fractions are of labelled frames; whole groups are assigned, so they are approximate.
    Use 0 for both to train on everything.
    If split_file exists, the saved split is reused (new groups not in it go to training);
    otherwise a new split is made and saved there (if a path is given).
    """
    groups = label_groups(keypoint_labels, split_by)

    if split_file is not None and os.path.exists(split_file):
        with open(split_file) as f:
            saved = json.load(f)
        if saved['split_by'] != split_by:
            raise ValueError(f"{split_file} was made with split_by='{saved['split_by']}'")
        val_groups = set(tuple(g) for g in saved['val'])
        test_groups = set(tuple(g) for g in saved['test'])
        print(f'Using saved split: {split_file}')
    else:
        # Shuffle the groups, then fill the test set, then the validation set
        sizes = Counter(groups.values())
        group_ids = list(sizes.keys())
        random.Random(seed).shuffle(group_ids)
        n_total = len(keypoint_labels)
        val_groups, test_groups = set(), set()
        n_val = n_test = 0
        for g in group_ids:
            if n_test < test_fraction * n_total:
                test_groups.add(g)
                n_test += sizes[g]
            elif n_val < val_fraction * n_total:
                val_groups.add(g)
                n_val += sizes[g]
        if split_file is not None:
            with open(split_file, 'w') as f:
                json.dump({'split_by': split_by, 'seed': seed,
                           'val': [list(g) for g in val_groups],
                           'test': [list(g) for g in test_groups]}, f, indent=1)

    train, val, test = {}, {}, {}
    for key, value in keypoint_labels.items():
        g = groups[key]
        if g in test_groups:
            test[key] = value
        elif g in val_groups:
            val[key] = value
        else:
            train[key] = value

    if len(train) == 0:
        raise ValueError('No labelled frames left for training')
    n_groups = lambda d: len(set(groups[k] for k in d))
    print(f'Labelled frames: {len(train)} train, {len(val)} validation, {len(test)} test '
          f'({n_groups(train)}, {n_groups(val)}, {n_groups(test)} {split_by}s)')
    return train, val, test


# --- Quick check (run by hand) ---
# import data_source
# keypoint_labels, landmark_labels = data_source.read_labels(label_base_folder)
# train, val, test = split_labels(keypoint_labels, 0.1, 0.1, split_by='run')
