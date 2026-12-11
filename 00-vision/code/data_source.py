"""
data_source.py -- how OUR labelled data are found and read from disk.

This is the only file that knows about our folder layout and file formats.
The dataset classes (localizer/localizer_dataset.py, keypoint/keypoint_dataset.py)
receive what this file produces and never look at folders themselves.

To use the vision models on differently organised data, edit or replace THIS FILE.
Keep the three outputs the same shape (described below) and nothing else needs to change.

Adapted from the code used for the paper (../original_code/): the folder-walking loops are copied
unchanged from the __init__ of the original MouseMultiframeLocalizerDataset / MouseMultiframeKeypointDataset
(which were identical), and the image-loading lines from their __getitem__.

---------------------------------------------------------------------------
What this file must provide
---------------------------------------------------------------------------

1. read_labels(label_base_folder) -> keypoint_labels, landmark_labels

   keypoint_labels : dict, one entry per labelled frame
       key   = (video id ..., frame number)  -- a tuple whose LAST element is the
               frame number (int) and whose other elements identify the video.
               Ours: (experiment, trial, arena, frame).
       value = {'image_folder': where that video's frames live (passed to load_frames),
                'coords': float array (n_keypoints, 2), pixel x, y; NaN = not labelled}
       ORDER MATTERS: the dataset finds the labels of neighbouring frames by position
       in this dict, so all labelled frames of one video must be consecutive and in
       increasing frame order. Labels that break this are still used, but lose their
       neighbouring-frame targets (weight 0).

   landmark_labels : dict, one entry per video
       key   = the video-id part of the keypoint key (key[:-1])
       value = whatever the crop functions in crop_settings.py need. Ours: a pandas
               DataFrame with rows x and y and one column per arena landmark (pot1..pot4,
               circle1..circle3, entrance_left, entrance_right).
       If your crop functions need no landmarks, return an empty dict: the datasets
       then pass None to them.

2. load_frames(image_folder, frame_numbers) -> list of 2-D uint8 arrays (grayscale)
       One image per requested frame number, in the same order, all the same shape
       (any shape; need not be square). The models need the labelled frame plus
       neighbours on each side (9 for the keypoint model at our settings, 1 for the
       localizer), so those frames must exist even though they are not labelled.

For inference (inference.py):

3. list_videos(video_base_folder) -> list of dicts, one per video:
       {'path': video file, 'key': video id (same form as key[:-1] above),
        'output_name': subfolder of the results folder for this video's tracks}

4. read_landmark_labels(landmark_base_folder, experiments) -> landmark_labels as above
       (also used by read_labels). If your crop functions need no landmarks, return {}.

5. absent_position(landmarks, key) -> [x, y] or None
       Where the animal is assumed to be when the localizer can't find it (ours: the
       tunnel entrance, since a missing mouse has gone into the tunnel). None = leave
       those frames empty.

6. frame_to_gray(frame) -> 2-D uint8 array: how a video frame (as read by OpenCV) becomes
       the grayscale image the models see. Must match how training frames were made.

Where frames are cropped and how large the network inputs are: crop_settings.py.
Keypoint count and left/right pairs: skeleton.py.
"""

import os
import numpy as np
import pandas as pd
import cv2 as cv
from utils import read_DLC_label_csv, read_label_csv, trial_arena_from_name, get_tunnel_center


def read_landmark_labels(landmark_base_folder, experiment_folders):
    """
    Arena landmarks for every video, used for cropping (crop_settings.py) and, at inference,
    for the position of the tunnel (absent_position below).
    Our layout: landmark_base_folder/<experiment>/<any name>.csv, DeepLabCut format,
    one row per video. Returns {(experiment, trial, arena): DataFrame with rows x, y and
    one column per landmark}.
    """
    # Read the landmark labels and organize them in a dictionary.
    # The keys are (experiment name, trial, arena)
    # Each element is a pandas dataframe with rows x and y, columns indexed by landmark names
    landmark_labels = {}
    for exp in experiment_folders:
        landmark_folder = os.path.join(landmark_base_folder, exp)
        csv_file = [file for file in os.listdir(landmark_folder) if '.csv' in file][0]
        csv_file = os.path.join(landmark_folder, csv_file)

        xcoords, ycoords, arena_names = read_DLC_label_csv(csv_file)

        trial_arena = [trial_arena_from_name(name) for name in arena_names]

        for i, (trial, arena) in enumerate(trial_arena):

            landmark_labels[(exp, trial, arena)] = pd.concat([
              xcoords.iloc[i],
              ycoords.iloc[i]
            ], axis=1).T

    return landmark_labels


def read_labels(label_base_folder):
    """
    Our layout:
      label_base_folder/
        finished_labels/<experiment>/<video folder>/labels.csv + img<frame>.png
        landmark_labels/<experiment>/<any name>.csv     (DeepLabCut format, one row per video)
        old_labeled_data/<video folder>/...             (older 5xFAD labels, optional)
    <video folder> names contain "Trial <n> arena <m>".
    """

    # "experiment" refers to 5xFAD, 24hr fast, 72hr fast, or refed.
    # Could later be extended to include neuropixel
    key_point_base_folder = os.path.join(label_base_folder, 'finished_labels')
    experiment_folders = os.listdir(key_point_base_folder)

    landmark_labels = read_landmark_labels(os.path.join(label_base_folder, 'landmark_labels'),
                                           experiment_folders)

    # List of tuples (experiment, path to folder of keypoint labels for that experiment)
    exp_and_paths = [
      (exp, os.path.join(label_base_folder, 'finished_labels/' + exp)) for exp in experiment_folders
    ]
    # Add the old labels, which are all 5xFAD, but live in a different place.
    # (New: only if that folder exists. The original code required it, so it failed
    # on any copy of the data without it, e.g. the example data.)
    old_labels_path = os.path.join(label_base_folder, 'old_labeled_data')
    if os.path.isdir(old_labels_path):
        exp_and_paths += [('5xFAD', old_labels_path)]

    # Read the keypoint labels from all folders and organize them into one dictionary.
    # The keys are (experiment name, trial, arena, frame).
    # Each element is a dictionary with the image folder name and the coordinates
    keypoint_labels = {}
    for exp, exp_path in exp_and_paths:

        trial_folders = os.listdir(exp_path)

        for trial_folder in trial_folders:

            trial, arena = trial_arena_from_name(trial_folder)

            trial_path = os.path.join(exp_path, trial_folder)
            csv_file = os.path.join(trial_path, 'labels.csv')

            xy, image_names, part_names = read_label_csv(csv_file)
            frames = [int(name.replace('.png', '').replace('img', '')) for name in image_names]

            for i in range(len(image_names)):

                # Skip frames in the .csv with no labels (TODO they shouldn't be there anyway)
                if np.isnan(xy[i,:,0]).all():
                    continue

                keypoint_labels[(exp, trial, arena, frames[i])] = {
                  'image_folder': trial_path,
                  'coords': xy[i]
                }

    return keypoint_labels, landmark_labels


def load_frames(image_folder, frame_numbers):
    """Our frames are PNGs named img<frame>.png, read as grayscale."""
    img_names = ['img' + str(f) + '.png' for f in frame_numbers]
    full_img_paths = [os.path.join(image_folder, name) for name in img_names]
    return [cv.imread(path, cv.IMREAD_GRAYSCALE) for path in full_img_paths]



# --- Quick check (run these lines by hand, e.g. in RStudio) ---
# label_base_folder = 'path/to/labeled_dataset'
# keypoint_labels, landmark_labels = read_labels(label_base_folder)
# len(keypoint_labels), len(landmark_labels)
# key = list(keypoint_labels.keys())[0]
# key, keypoint_labels[key]['coords'].shape
# imgs = load_frames(keypoint_labels[key]['image_folder'], [key[-1]])
# imgs[0].shape


# ======================================================================
# Inference: finding videos and per-video information
# ======================================================================

def list_videos(video_base_folder):
    """
    Our layout: video_base_folder/<experiment>/<video>.mp4, video names containing
    "Trial <n> arena <m>". Experiments whose name contains '5xFAD' are skipped (not part
    of this study). Results go to <results folder>/<experiment>/<video name without .mp4>/.
    """
    videos = []
    for exp in os.listdir(video_base_folder):
        if '5xFAD' in exp:
            continue
        for file in os.listdir(os.path.join(video_base_folder, exp)):
            trial, arena = trial_arena_from_name(file)
            videos.append({'path': os.path.join(video_base_folder, exp, file),
                           'key': (exp, trial, arena),
                           'output_name': os.path.join(exp, file.replace('.mp4', ''))})
    return videos


def absent_position(landmarks, key):
    """
    Our arenas: a mouse the localizer can't see is in the tunnel to the home cage, so it is
    placed at the tunnel entrance. The entrance was labelled differently in the metabolic
    (24hr / 72hr fast batches) and 5xFAD arenas; get_tunnel_center handles both. The refed
    batch was labelled like the 5xFAD arenas (both entrance points), so it uses that rule.
    """
    arena_type = 'metabolic' if '24hr' in key[0] or '72hr' in key[0] else '5xFAD'
    return get_tunnel_center(landmarks, arena_type)


def frame_to_gray(frame):
    """Our videos are grayscale stored as 3 identical colour channels: take the first."""
    return frame[..., 0]
