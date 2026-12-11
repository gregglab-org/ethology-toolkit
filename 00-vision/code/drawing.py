"""
drawing.py -- draw keypoints and skeleton lines, for any keypoint set in config.yaml.

Generalises plot_mouse_lines() from the original utils.py, which had our 14-point
skeleton written into it. The lines now come from the 'skeleton' section of config.yaml.

  draw_skeleton(image, coords, ...)  draws onto a video frame (OpenCV), for videos
  plot_skeleton(coords, ...)         draws on the current matplotlib axes, for quick checks
"""

import numpy as np
import cv2 as cv
import skeleton

# One colour per skeleton line (BGR for OpenCV), reused in order if there are more lines
LINE_COLORS = [(80, 80, 255), (80, 220, 80), (255, 160, 60), (0, 220, 255), (255, 80, 255), (255, 255, 80)]


def draw_skeleton(image, coords, conf=None, min_conf=0.0, lines=None, scale=1.0,
                  thickness=1, radius=2, point_color=(255, 255, 255)):
    """
    Draw one animal's skeleton onto image (modified in place, also returned).
    coords:   (n_keypoints, 2) pixel x, y in the original video; NaN = missing
    conf:     optional (n_keypoints,) confidences; points below min_conf are not drawn
    lines:    dict of line name -> keypoint indices (default: skeleton.SKELETON_LINES)
    scale:    factor the image was enlarged by, relative to the video
    """
    lines = skeleton.SKELETON_LINES if lines is None else lines
    coords = np.array(coords, dtype=float)
    if conf is not None:
        coords[np.array(conf) < min_conf] = np.nan
    ok = ~np.isnan(coords[:, 0])
    # OpenCV draws at integer positions; shift=4 gives 1/16-pixel precision
    pts = np.round(np.nan_to_num(coords) * scale * 16).astype(int)
    for i, (name, idx) in enumerate(lines.items()):
        color = LINE_COLORS[i % len(LINE_COLORS)]
        for a, b in zip(idx[:-1], idx[1:]):
            if ok[a] and ok[b]:
                cv.line(image, tuple(pts[a]), tuple(pts[b]), color, thickness, cv.LINE_AA, shift=4)
    for p in np.where(ok)[0]:
        cv.circle(image, tuple(pts[p]), radius * 16, point_color, -1, cv.LINE_AA, shift=4)
    return image


def plot_skeleton(coords, lines=None, color='red', lw=1, s=2):
    """Matplotlib version (replaces the original plot_mouse_lines)."""
    import matplotlib.pyplot as plt
    lines = skeleton.SKELETON_LINES if lines is None else lines
    coords = np.asarray(coords)
    for idx in lines.values():
        plt.plot(coords[idx, 0], coords[idx, 1], color=color, lw=lw)
    plt.scatter(coords[:, 0], coords[:, 1], color=color, s=s)
