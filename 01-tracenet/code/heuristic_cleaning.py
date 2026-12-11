"""
heuristic_cleaning.py -- remove implausible keypoints from raw vision tracks, without a model.

TRACE-net is trained on cleaned tracks: the cleaned points are the targets it learns to output.
Cleaning finds what is normal for each session from its most confident points, then repeatedly
deletes the point in each frame that most violates it:
  - distances between two points far outside their usual range (above 1.25 x the 97.5th
    percentile, or below 0.75 x the 2.5th);
  - triangles of three core points with the wrong handedness (a mirror-image body);
  - points that jump between frames (more than 1.5 x the 97.5th percentile of confident movement).
Each round deletes the worst point per frame (if its score is at least vote_thresh); it stops when
a round deletes fewer than stop_thresh points, or after max_iter rounds.

Adapted from read_trial_data() in the lab's original pointnet_training.py (identical copies were in
pointnet_inference.py and mouse_data_utils.py). The arithmetic is unchanged; generalised:
  - file reading moved to tracenet_data.py (this works on arrays);
  - "the first 12 points" (all but the two distal tail points) is now `core`, from tracenet_settings.FREE_POINTS;
  - the point used to judge whether the animal emerged (nose) and the frame count are arguments;
  - progress printing is optional (verbose).
"""

import numpy as np
from itertools import combinations


def clean_tracks(xy, confidence, core, emerge_point=0, min_confident_frames=10000,
                 conf_thresh=0.35, high_conf_thresh=0.5, vote_thresh=0.05,
                 max_iter=25, stop_thresh=1, verbose=False, return_mask=False):
    """
    xy:          (frames, keypoints, 2) raw vision coordinates
    confidence:  (frames, keypoints)
    core:        indices of the reliable body points (all but free-moving ones such as tail tips),
                 in increasing order
    Returns cleaned float32 coordinates with deleted points set to NaN, or None if emerge_point
    is confidently tracked in fewer than min_confident_frames frames (animal never came out).
    With return_mask=True (new), returns (cleaned coordinates, mask) where mask (frames x keypoints)
    is True for every point removed (low confidence or flagged by the rules), so the raw values can
    be kept alongside.
    """
    xy_coordinates = np.array(xy, dtype=np.float32)
    nframes, npoints, _ = xy_coordinates.shape
    core_set = set(core)
    triangles_core = list(combinations(core, 3))

    xy_coordinates[confidence < conf_thresh] = np.nan

    # Use a conservative confidence threshold to measure distance and orientation statistics
    # (only the most confident points)
    strong_mask = confidence > high_conf_thresh

    if strong_mask[:, emerge_point].sum() < min_confident_frames:
        if verbose:
            print("the animal likely didn't emerge in this session")
        return None

    # Measure pairwise distances
    pair_over_thresh = {}
    pair_under_thresh = {}
    for p1 in range(npoints-1):
        for p2 in range(p1+1, npoints):
            dists = np.linalg.norm(xy_coordinates[:,p1] - xy_coordinates[:,p2], axis=-1)

            high_conf_mask = strong_mask[:,p1] & strong_mask[:,p2] & (~np.isnan(dists))
            conf_dists = dists[high_conf_mask]
            high_percentile = np.quantile(conf_dists, .975)
            low_percentile = np.quantile(conf_dists, .025)

            # How far above the max threshold, normalized
            thresh = high_percentile * 1.25
            over_thresh = np.maximum(dists - thresh, 0) / high_percentile
            over_thresh[np.isnan(over_thresh)] = 0

            thresh = low_percentile * .75
            under_thresh = np.maximum(thresh - dists, 0) / high_percentile
            under_thresh[np.isnan(under_thresh)] = 0

            pair_over_thresh[(p1,p2)] = over_thresh
            pair_under_thresh[(p1,p2)] = under_thresh

    # Measure triangle determinants (core points only)
    triangle_bad_orient = {}
    for p1, p2, p3 in triangles_core:

        side1 = xy_coordinates[:,p2] - xy_coordinates[:,p1]
        side2 = xy_coordinates[:,p3] - xy_coordinates[:,p1]

        side1 = side1 / np.linalg.norm(side1, axis=-1, keepdims=True)
        side2 = side2 / np.linalg.norm(side2, axis=-1, keepdims=True)

        triangles = np.stack([side1, side2], axis=-1)
        dets = np.linalg.det(triangles)

        # Compute the median using only the highest confidence points
        high_conf_mask = strong_mask[:,p1] & strong_mask[:,p2] & strong_mask[:,p3] & (~np.isnan(dets))
        median = np.median(dets[high_conf_mask])

        sign = median > 0
        signs = dets > 0

        wrong_sign = signs != sign
        far_away = np.abs(dets - median) > 0.3
        triangle_bad_orient[(p1,p2,p3)] = wrong_sign & far_away

    # Measure statistics for teleporting
    diffs = np.diff(xy_coordinates, axis=0)
    diff_mag = np.linalg.norm(diffs, axis=-1)

    high_conf_points = xy_coordinates.copy()
    high_conf_points[~strong_mask] = np.nan
    high_conf_diffs = np.diff(high_conf_points, axis=0)
    high_conf_diff_mag = np.linalg.norm(high_conf_diffs, axis=-1)
    percentiles = np.nanquantile(high_conf_diff_mag, 0.975, axis=0)

    thresh = percentiles * 1.5
    move_over_thresh = np.maximum(diff_mag - thresh, 0) / percentiles

    i = 0
    total_mask = confidence < conf_thresh
    while i < max_iter:
        i += 1

        # Vote against points that are too far away from each other
        dist_votes = np.zeros((nframes, npoints))
        for p1 in range(npoints-1):
            for p2 in range(p1+1, npoints):

                vote_weight = pair_over_thresh[(p1,p2)] + pair_under_thresh[(p1,p2)]
                already_missing = total_mask[:,p1] | total_mask[:,p2]
                vote_weight[already_missing] = 0

                # Free points (e.g. the tail) can never vote against other points,
                # but other points can vote against them. (As in the original, the vote against
                # the first point of a pair depends only on whether the second is a core point.)
                if p2 in core_set:
                    dist_votes[:,p1] += vote_weight
                dist_votes[:,p2] += vote_weight

        # Vote against points that are part of a wrongly oriented triangle
        orient_votes = np.zeros((nframes, npoints))
        for p1, p2, p3 in triangles_core:
            bad_orient = triangle_bad_orient[(p1,p2,p3)].copy()
            already_missing = total_mask[:,p1] | total_mask[:,p2] | total_mask[:,p3]
            bad_orient[already_missing] = False

            orient_votes[bad_orient, p1] += 1
            orient_votes[bad_orient, p2] += 1
            orient_votes[bad_orient, p3] += 1

        # Vote against points that teleport
        smooth_votes = np.zeros((nframes, npoints))
        for p in range(npoints):
            teleported_score = move_over_thresh[:,p].copy()
            already_missing = total_mask[:-1,p] | total_mask[1:,p]
            teleported_score[already_missing] = 0

            smooth_votes[:-1, p] += teleported_score
            smooth_votes[1:, p] += teleported_score

        # Weigh the votes by how many points contribute to each point
        dist_votes /= (npoints - 1)
        orient_votes /= ((len(core)-1) * (len(core)-2) / 2)

        votes = smooth_votes + dist_votes + orient_votes

        # Remove points that exceed a threshold,
        # removing only the worst k points unless there are ties
        k = 1
        thr = np.partition(votes, -k, axis=1)[:, -k]          # k-th largest value per row
        thr = np.maximum(thr, vote_thresh)
        mask = votes >= thr[:, None]                          # deletes >= threshold (may be >k)

        total_mask = total_mask | mask

        if verbose:
            print(f'  cleaning round {i}: {mask.sum()} points removed')
        if mask.sum() < stop_thresh:
            break

    xy_coordinates[total_mask] = np.nan
    if return_mask:
        return xy_coordinates, total_mask
    return xy_coordinates
