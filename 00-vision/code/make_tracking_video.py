# make_tracking_video.py -- draw tracked keypoints and the skeleton on a video, to check tracking.
#
# Draws the lines defined in config.yaml
# ('skeleton' section), so it works for any keypoint set. Works with the raw vision output
# (xy_coordinates.pkl + confidence.pkl from inference.py) and with TRACE-net output
# ('<video> coordinates.pkl', no confidence file).
#
# Run line by line / chunk by chunk, or from the command line:
#     python make_tracking_video.py --VIDEO "path/to/videos/24hr_fast/Trial     1 arena1.mp4" \
#         --TRACKS "path/to/tracks/24hr_fast/Trial     1 arena1/xy_coordinates.pkl" --FRAME_RANGE 10000,10500

import os
import sys
import pickle as pkl
import numpy as np
import cv2 as cv

# ======================================================================
# Settings
# ======================================================================
# The UPPER_CASE names below are this script's settings. The values written here are defaults:
#  - from the command line, --NAME value replaces any of them (read by training_utils.override_settings);
#  - running line by line (e.g. RStudio), edit them here. Paths left '' must be filled in.

VIDEO = ''                   # the video file (required)
TRACKS = ''                  # its tracks: xy_coordinates.pkl or '<video> coordinates.pkl' (required)
CONFIDENCE = ''              # confidence.pkl to hide low-confidence points; '' = look next to TRACKS, none if absent
MIN_CONF = 0.25              # points below this confidence are not drawn
OUTPUT = ''                  # output .mp4; '' = next to TRACKS, named after the video and frame range
FRAME_RANGE = '0,750'        # first,last frame to draw (last not included); '' = whole video
SCALE = 2.0                  # enlarge frames by this factor (small videos are easier to judge enlarged)
LINE_THICKNESS = 1
POINT_RADIUS = 2

# The 00-vision/code folder (this file's folder). Found automatically when this file is run;
# when running line by line, set it by hand.
CODE_FOLDER = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else ''

# ======================================================================

if not CODE_FOLDER:
    raise ValueError('Set CODE_FOLDER (in Settings) to the 00-vision/code folder of this repository')
sys.path.insert(0, CODE_FOLDER)
import training_utils, drawing, skeleton
training_utils.override_settings(globals())   # command-line options, if any
training_utils.require(globals(), ['VIDEO', 'TRACKS'])

with open(TRACKS, 'rb') as f:
    tracks = pkl.load(f).astype(float)
if not CONFIDENCE and os.path.basename(TRACKS) == 'xy_coordinates.pkl':
    candidate = os.path.join(os.path.dirname(TRACKS), 'confidence.pkl')
    CONFIDENCE = candidate if os.path.exists(candidate) else ''
confidence = None
if CONFIDENCE:
    with open(CONFIDENCE, 'rb') as f:
        confidence = pkl.load(f).astype(float)
if tracks.shape[1] != skeleton.N_KEYPOINTS:
    raise ValueError(f'Tracks have {tracks.shape[1]} keypoints; config.yaml lists {skeleton.N_KEYPOINTS}')

vid = cv.VideoCapture(VIDEO)
total_frames = int(vid.get(cv.CAP_PROP_FRAME_COUNT))
fps = vid.get(cv.CAP_PROP_FPS)
width = int(vid.get(cv.CAP_PROP_FRAME_WIDTH))
height = int(vid.get(cv.CAP_PROP_FRAME_HEIGHT))
first, last = (0, total_frames) if not FRAME_RANGE else map(int, FRAME_RANGE.split(','))
last = min(last, total_frames, len(tracks))

if not OUTPUT:
    name = os.path.splitext(os.path.basename(VIDEO))[0].replace(' ', '_')
    OUTPUT = os.path.join(os.path.dirname(TRACKS), f'{name}_frames{first}-{last - 1}_tracking.mp4')
size = (int(round(width * SCALE)), int(round(height * SCALE)))
writer = cv.VideoWriter(OUTPUT, cv.VideoWriter_fourcc(*'mp4v'), fps, size)

# Read from the start rather than jumping to `first`: jumping is not always frame-exact in
# compressed video, and the drawing must line up with the right frame
for f in range(last):
    ret, frame = vid.read()
    if not ret:
        break
    if f < first:
        continue
    frame = cv.resize(frame, size, interpolation=cv.INTER_LINEAR)
    conf = None if confidence is None else confidence[f]
    drawing.draw_skeleton(frame, tracks[f], conf=conf, min_conf=MIN_CONF, scale=SCALE,
                          thickness=LINE_THICKNESS, radius=POINT_RADIUS)
    cv.putText(frame, str(f), (8, 22), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)
    writer.write(frame)

writer.release()
print(f'Saved {OUTPUT} ({last - first} frames)')
