"""
crop_settings.py -- what each vision model sees: where the video frame is cropped,
and the size of the network input the crop is resized to.

Edit this file for a new setup (camera, resolution, arena shape, animal size).
The dataset classes call the two functions below and use whatever they return.
The defaults reproduce the lab's original pipeline exactly.

Adapted from constants that were written into the original dataset classes
(localizer: square of 2.3 arena radii around the arena centre, resized to 128 x 128;
keypoint model: square of 1.1 arena radii around the animal, resized to 144 x 144).
Inference must use the same settings as training: the training scripts store this file's text
in every checkpoint, and inference.py uses that stored copy (see ../README.md, "Inference").

---------------------------------------------------------------------------
What matters when choosing crop and input sizes
---------------------------------------------------------------------------

1. Network input sides must be multiples of NETWORK_SIZE_MULTIPLE (8).
   Both networks halve the image 3 times on the way down (2 x 2 x 2 = 8) and double it
   3 times on the way up, joining each upsampled layer to the matching downsampled one.
   A side that is not a multiple of 8 gets rounded at some halving, the layers no longer
   line up, and the network fails with a shape error. If the architecture gains or loses
   a halving step, change NETWORK_SIZE_MULTIPLE to 2 ** (number of halvings).
   Width and height are independent: the localizer input need not be square.

2. Localizer (finds the animal; stage 1). Its input only needs a standard shape,
   kept small so the network is cheap, but large enough that the animal is still
   clearly visible: about 15-25 pixels long in the network input. (Ours: 17-25 px.)
   The crop itself only trims away parts of the frame the animal can never be in.
   The whole frame is a fine choice (see localizer_crop_full_image below); we cropped
   to the arena circle only to save computation.

3. Keypoint model (places the keypoints; stage 2). Square crop around the animal.
   - Crop width (video pixels): big enough to hold the whole animal in any pose, with a
     margin for the localizer's error. Ours: 1.1 arena radii, about 2-3 body lengths.
   - Input width (network pixels): about the crop's native resolution, so no detail is
     thrown away and nothing is upsampled much. Ours: crops were ~115-176 video pixels
     wide (two camera setups), so 144 was the nearest multiple of 8 in between. The
     animal then spans 40-58 px of the input.

4. Keep sizes in proportion to the animal, not to the image. If the camera is farther
   away, the animal is smaller in pixels: shrink the crops (or downsample less) so it
   ends up at a similar size in the network input.

---------------------------------------------------------------------------
What the functions must return
---------------------------------------------------------------------------

localizer_crop(image_shape, landmarks) -> center, crop_size, input_size
    image_shape : (height, width) of the video frame
    landmarks   : this video's entry from data_source.read_labels() (may be None)
    center      : array [x, y], centre of the crop in video pixels
    crop_size   : (width, height) of the crop in video pixels
    input_size  : (width, height) of the network input; multiples of 8
    The crop is resized from crop_size to input_size. Use the same ratio for width and
    height, or the animal is stretched.

keypoint_crop(image_shape, landmarks) -> crop_width, input_width
    crop_width  : side of the square crop in video pixels
    input_width : side of the square network input; a multiple of 8
    (The crop is centred on the animal by the dataset, not here.)
"""

import numpy as np
from utils import get_arena_circle

# Number of times the networks halve the image (3), as a size multiple: 2 ** 3
NETWORK_SIZE_MULTIPLE = 8


def network_size(n):
    """Round a length to the nearest valid network input length (a multiple of 8, at least 8)."""
    return max(NETWORK_SIZE_MULTIPLE, int(round(n / NETWORK_SIZE_MULTIPLE)) * NETWORK_SIZE_MULTIPLE)


def check_network_size(*sizes):
    for s in sizes:
        if s % NETWORK_SIZE_MULTIPLE != 0:
            raise ValueError(f'Network input side {s} is not a multiple of {NETWORK_SIZE_MULTIPLE}')


# =====================================================================
# Localizer
# =====================================================================

def localizer_crop_arena_circle(image_shape, landmarks):
    """OURS (the original): a square of 2.3 arena radii centred on the arena circle,
    resized to 128 x 128. Needs landmarks circle1..circle3."""
    center, radius = get_arena_circle(landmarks)
    crop_size = int(radius * 2 * 1.15)
    input_size = 128
    check_network_size(input_size)
    return center, (crop_size, crop_size), (input_size, input_size)


# For the full-frame option: how many video pixels per network pixel.
# Choose it so the animal is ~15-25 network pixels long:
#   LOCALIZER_DOWNSAMPLE ~= animal body length in video pixels / 20
# (Ours would be ~2 for the 400 x 300 videos and ~3 for the 512 x 384 videos.)
LOCALIZER_DOWNSAMPLE = 3

def localizer_crop_full_image(image_shape, landmarks):
    """The whole frame, downsampled by LOCALIZER_DOWNSAMPLE. Needs no landmarks and works
    for any frame shape. The network input is rounded to multiples of 8, and the crop is
    set to exactly LOCALIZER_DOWNSAMPLE times that, so width and height are scaled
    equally; the crop is a few pixels larger or smaller than the frame (padding is zeros)."""
    h, w = image_shape
    input_size = (network_size(w / LOCALIZER_DOWNSAMPLE), network_size(h / LOCALIZER_DOWNSAMPLE))
    crop_size = (int(round(input_size[0] * LOCALIZER_DOWNSAMPLE)),
                 int(round(input_size[1] * LOCALIZER_DOWNSAMPLE)))
    center = np.array([w / 2, h / 2])
    return center, crop_size, input_size


# The function the localizer dataset uses. Switch here.
localizer_crop = localizer_crop_arena_circle
# localizer_crop = localizer_crop_full_image


# =====================================================================
# Keypoint model
# =====================================================================

def keypoint_crop_arena_radius(image_shape, landmarks):
    """OURS (the original): crop 1.1 arena radii wide, resized to 144 x 144.
    Scales the crop with the arena, which for us scaled with the animal."""
    center, radius = get_arena_circle(landmarks)
    crop_width = int(radius * 1.1)
    input_width = 144
    check_network_size(input_width)
    return crop_width, input_width


# For the fixed-size option: crop width in video pixels (about 2-3 animal body lengths)
KEYPOINT_CROP_PX = 150

def keypoint_crop_fixed(image_shape, landmarks):
    """A fixed crop width for every video (same camera distance throughout), with the
    network input at about the crop's native resolution. Needs no landmarks."""
    crop_width = KEYPOINT_CROP_PX
    input_width = network_size(KEYPOINT_CROP_PX)
    return crop_width, input_width


# The function the keypoint dataset uses. Switch here.
keypoint_crop = keypoint_crop_arena_radius
# keypoint_crop = keypoint_crop_fixed


# --- Quick check (run by hand): sizes for a frame shape ---
# localizer_crop_full_image((300, 400), None)    # our small videos, full frame
# localizer_crop_full_image((1080, 1440), None)  # a larger camera
