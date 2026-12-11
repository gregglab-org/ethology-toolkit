# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)

import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import gc
import time
import sys
import pickle as pkl

# Import my mouse utility functions
small_models_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/pointnet/metrics_and_demos/small_comparison_models/'
sys.path.append(small_models_folder)

from mouse_data_utils import (
  blur, find_nan_gaps, lerp, fill_nan_gaps,
  num, nanrange, hist,
  read_DLC_label_csv, trial_arena_from_name,
  get_arena_circle, get_tunnel_center,
  count_parameters,
  plot_mouse_lines,
  extract_padded_crop,
  coords_from_maps_topk, single_frame_MSE,
  save, load
)

from pointnet_architecture import (
  PointCorrectionNet,
  layer_loss
)


device='cuda'

raw_tracking_folder = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/pointnet/' + 
  'metrics_and_demos/small_comparison_models/inference_results/5008/vision'
)
# For using the best vision outputs
raw_tracking_folder = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/tracking_results/raw_vision/'
)
# 'exp' for 'experiment' folders (24hr_fast, 72hr_fast, refed, maybe 5xFAD)
exp_folders = os.listdir(raw_tracking_folder)

# Create a list of full paths for all the tracking data
all_data_folders = []
for exp in exp_folders:
    exp_path = os.path.join(raw_tracking_folder, exp)
    trials = os.listdir(exp_path)
    trials = [os.path.join(exp_path, t) for t in trials]
    # There was a mistake where some folders exist with no results in them
    trials = [t for t in trials if len(os.listdir(t)) > 0]
    all_data_folders.extend(trials)

# create a subsample of trials to load
# this is probably unnecessary, they can all fit comfortably into RAM
# trial_subsample = np.random.choice(len(all_data_folders), 206, replace=False)
trial_subsample = range(len(all_data_folders))
trial_subsample = [all_data_folders[i] for i in trial_subsample]

# Reads the coordinates and confidence values from a folder for one tria.
# optionally "cleans" the data using a heuristic method
def read_trial_data(
  folder, clean=True, 
  conf_thresh = 0.35, high_conf_thresh = 0.5, vote_thresh = 0.05,
  max_iter = 25, stop_thresh = 1
):

    xyfile = os.path.join(folder, 'xy_coordinates.pkl')
    conffile = os.path.join(folder, 'confidence.pkl')
    xy_coordinates = load(xyfile).astype(np.float32)
    confidence = load(conffile)
    
    xy_coordinates = xy_coordinates.astype(np.float32)
    

    
    if clean:
        
        nframes, npoints, _ = xy_coordinates.shape
        xy_coordinates[confidence < conf_thresh] = np.nan
        
        # Use a conservative confidence threshold to measure distance and orientation statistics
        # (only the most confident points)
        strong_mask = confidence > high_conf_thresh
        
        if strong_mask[:,0].sum() < 10000:
            print("the mouse likely didn't emerge for this trial")
            return None
        
        
        # Measure pairwise distances
        #pair_dists = {}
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
                
                #pair_dists[(p1,p2)] = dists
                pair_over_thresh[(p1,p2)] = over_thresh
                pair_under_thresh[(p1,p2)] = under_thresh
                
        
        # Measure triangle determinants
        npoints_core = 12 # exclude tail points from all triangle voting
        median_dets = {}
        triangle_bad_orient = {}
        for p1 in range(npoints_core - 2):
            for p2 in range(p1 + 1, npoints_core - 1):
                for p3 in range(p2 + 1, npoints_core):
                    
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
                    bad_orient = wrong_sign & far_away
                        
                    #triangle_dets[(p1,p2,p3)] = dets
                    median_dets[(p1,p2,p3)] = median
                    triangle_bad_orient[(p1,p2,p3)] = bad_orient
        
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
            
            
        i=0
        total_mask = confidence < conf_thresh
        #total_mask = np.zeros(confidence.shape).astype(np.bool_)
        while i < max_iter:
            
            i+=1
            # p1=0
            # p2=1
            # p3=2
            
            
            # Vote against points that are too far away from each other
            dist_votes = np.zeros((nframes, npoints))
            for p1 in range(npoints-1):
                for p2 in range(p1+1, npoints):
                    
                    vote_weight = pair_over_thresh[(p1,p2)] + pair_under_thresh[(p1,p2)]
                    already_missing = total_mask[:,p1] | total_mask[:,p2]
                    vote_weight[already_missing] = 0
                    
                    # The tail can never vote against the other points,
                    # but other points can vote against the tail
                    if p2 <= 11:
                        dist_votes[:,p1] += vote_weight
                    dist_votes[:,p2] += vote_weight

            # Vote agains points that are part of a wrongly oriented triangle
            orient_votes = np.zeros((nframes, npoints))
            for p1 in range(npoints_core - 2):
                for p2 in range(p1 + 1, npoints_core - 1):
                    for p3 in range(p2 + 1, npoints_core):
                        
                        bad_orient = triangle_bad_orient[(p1,p2,p3)].copy()
                        already_missing = total_mask[:,p1] | total_mask[:,p2] | total_mask[:,p3]
                        bad_orient[already_missing] = False

                        orient_votes[bad_orient, p1] += 1
                        orient_votes[bad_orient, p2] += 1
                        orient_votes[bad_orient, p3] += 1
            
            # Vote agains points that teleport
            smooth_votes = np.zeros((nframes, npoints))
            for p in range(npoints):
                
                teleported_score = move_over_thresh[:,p].copy()
                already_missing = total_mask[:-1,p] | total_mask[1:,p]
                teleported_score[already_missing] = 0
                
                smooth_votes[:-1, p] += teleported_score
                smooth_votes[1:, p] += teleported_score
                
            
            # Weigh the votes by how many points contribute to each point
            dist_votes /= (npoints - 1)
            orient_votes /= ((npoints_core-1) * (npoints_core-2) / 2)
            
            votes = smooth_votes + dist_votes + orient_votes
            
            # Remove points that exceed a threshold,
            # removing only the worst k points unless there are ties
            k = 1
            thr = np.partition(votes, -k, axis=1)[:, -k]          # k-th largest value per row
            thr = np.maximum(thr, vote_thresh)
            mask = votes >= thr[:, None]                          # deletes >= threshold (may be >k)
            
            #xy_coordinates[mask] = np.nan
            
            total_mask = total_mask | mask
            
            print(mask.sum())
            if mask.sum() < stop_thresh:
                break

        xy_coordinates[total_mask] = np.nan
        # f=10000-5
        # f=f+1
        # plt.clf()
        # plot_mouse_lines(xy_coordinates[f], linecol='black')
        # plt.gca().set_aspect('equal')
        # plt.show()
                    

    return {'xy': xy_coordinates, 'conf': confidence}



# Load all the cleaned data
train_data_list = []
for folder in trial_subsample:
    data = read_trial_data(folder)
    if data is not None:
        train_data_list += [data]
    _=gc.collect()
    print('---------')
    print(len(train_data_list))
    

part_names = [
  'nose', 'head_center', 'ear_left', 'ear_right', 'neck', 
  'body_left', 'body_center', 'body_right', 
  'hip_left', 'hip_center', 'hip_right', 
  'tail_base', 'tail_center', 'tail_tip'
]
pid = {name: i for i, name in enumerate(part_names)}

# Define the probabilities that certain pairs of points will be swapped during augmentation
C = np.ones((14,14))
C[pid['ear_left'], pid['ear_right']] = 3
C[pid['body_left'], pid['body_right']] = 3
C[pid['hip_left'], pid['hip_right']] = 3
C[pid['nose'], pid['tail_base']] = 3
C[:, pid['tail_center']] = 1/3
C[:, pid['tail_tip']] = 1/10

iu, ju = np.tril_indices(14, k=1)
weights = C[iu, ju]
weights = weights / weights.sum()

swap_matrix = {'i': iu, 'j': ju, 'p': weights}


def delete_halfplane_augmentation(xy, missing=None, max_iters=10, allowed_deletions=0.8):
    
    if missing is None:
        missing = np.isnan(xy[...,0])
    
    # We need to keep a count of the missing points (excluding the tail) so we don't delete too many
    num_missing = missing[:,:12].sum()
    total_pts = len(xy) * 12
    non_missing = xy[~missing]
    
    # Repeate sampling until we get one that doesn't delete too many points
    iters = 0
    while True:
        iters += 1
        
        # Sample a non missing point from any frame and draw a random line through it.
        # Delete all points on one side of the line to simulate occlusion
        pt = non_missing[np.random.choice(len(non_missing))]
        theta = np.random.uniform(0, 2*np.pi)
        line = np.array([np.cos(theta), np.sin(theta)])
        vec_from_pt = xy - pt
        # Sign of the dot product tells us which side of the line a point is on
        dots = np.sum(line * vec_from_pt, axis=-1)
        below_line = dots < 0
        num_below_line = below_line[:,:12].sum()
        
        # missing and below line are mutually exclusive (NAs always compare false under <)
        total_missing = num_missing + num_below_line
        not_too_many_missing = total_missing <= total_pts * allowed_deletions
        if not_too_many_missing or iters >= max_iters:
            break
    
    # If we never found a good sample, don't delete anything
    if iters >= max_iters:
        below_line[...] = False
        pt = None
        line = None
    
    return below_line, iters, pt, line

def delete_time_chunk_augmentation(xy, missing=None, lam=3, max_iters=10, allowed_deletions=0.8):
    
    if missing is None:
        missing = np.isnan(xy[...,0])
    
    # We need to keep a count of the missing points (excluding the tail) so we don't delete too many
    non_missing = ~(missing[:,:12])
    num_missing = missing[:,:12].sum()
    nframes = len(xy)
    total_pts = nframes * 12

    delete = None
    for k in range(max_iters):

        # sample a random chunk size
        size = np.random.poisson(lam=lam)
        # sample a random start frame
        f = np.random.choice(nframes + size) - size
        start = max(0, f)
        stop = min(f+size, nframes)
        actual_size = stop - start
        
        if actual_size < 1:
          continue
        
        num_new_deletions = non_missing[start:stop].sum()
        not_too_many_missing = num_new_deletions + num_missing <= allowed_deletions*total_pts
        
        if not_too_many_missing:
          delete = (start, stop)
          break

    delete_mask = np.full(xy.shape[:2], False)

    if delete is not None:
        start, stop = delete
        delete_mask[start:(stop+1)] = True
        
    return delete_mask, delete

    
    

    
def delete_isolated_pts_augmentation(xy, delete_prob=0.05):
    
    rand = np.random.uniform(size=xy.shape[:-1])
    delete = rand < delete_prob
    
    return delete, np.where(delete)

def permute_augmentation_old(xy, missing=None, swap_prob=0.5, reuse_prob=0.65, max_swaps=4, swap_matrix=None):
    
    if missing is None:
        missing = np.isnan(xy[...,0])
    
    if swap_matrix is not None:
        iu, ju, p = swap_matrix['i'], swap_matrix['j'], swap_matrix['p']
    
    swap_history = []
    prev_swaps = []
    for f in range(len(xy)):
        
        frame_swap_hist = []
        usable_prev_swaps = prev_swaps.copy()
        i=0
        while np.random.uniform() < swap_prob and i < max_swaps:
            i+=1
            # Sometimes we generate a new transposition, sometimes we use an old one
            if np.random.uniform() < reuse_prob and len(usable_prev_swaps) > 0:
                # We don't want to use the same trans twice in the same frame
                prev_index = np.random.choice(len(usable_prev_swaps))
                pair = usable_prev_swaps.pop(prev_index)
            else:
                if swap_matrix is not None:
                    k = np.random.choice(len(p), p=p)
                    pair = np.array((iu[k], ju[k]))
                else:
                    pair = np.random.choice(range(14), 2, replace=False)
                    
                prev_swaps.append(pair)
            
            xy[f, pair] = xy[f, pair[::-1]]
            missing[f, pair] = missing[f, pair[::-1]]
            
            frame_swap_hist.append(pair)
            
        swap_history.append(frame_swap_hist)
            
    return xy, missing, swap_history

def permute_augmentation(xy, swap_prob=0.5, reuse_prob=0.65, max_swaps=4, swap_matrix=None):
    
    
    if swap_matrix is not None:
        iu, ju, p = swap_matrix['i'], swap_matrix['j'], swap_matrix['p']
    
    swap_history = []
    prev_swaps = []
    for f in range(len(xy)):
        
        frame_swap_hist = []
        usable_prev_swaps = prev_swaps.copy()
        i=0
        while np.random.uniform() < swap_prob and i < max_swaps:
            i+=1
            # Sometimes we generate a new transposition, sometimes we use an old one
            if np.random.uniform() < reuse_prob and len(usable_prev_swaps) > 0:
                # We don't want to use the same trans twice in the same frame
                prev_index = np.random.choice(len(usable_prev_swaps))
                pair = usable_prev_swaps.pop(prev_index)
            else:
                if swap_matrix is not None:
                    k = np.random.choice(len(p), p=p)
                    pair = np.array((iu[k], ju[k]))
                else:
                    pair = np.random.choice(range(14), 2, replace=False)
                    
                prev_swaps.append(pair)
            
            xy[f, pair] = xy[f, pair[::-1]]

            frame_swap_hist.append(pair)
            
        swap_history.append(frame_swap_hist)
            
    return xy, swap_history


def noise_augmentation(xy, std, scale_range, noise_prob=0.5, correlation_prob=0.5):
    
    #std = np.sqrt(np.nanvar(xy[:,:,0]) + np.nanvar(xy[:,:,1]))
    scale = np.random.uniform(scale_range[0], scale_range[1])
    noise = np.random.normal(0, std * scale, xy.shape)
    
    # For big, correlated noise additions, we need some valid points to have any hope.
    # These simulate some (not all) points being very far off.
    # I think doing this before the "correlation" loop makes more sense than after
    if noise_prob < 1:
        no_noise = np.random.uniform(size=xy.shape[:-1]) > noise_prob
        noise[no_noise] *= 0
    
    nframes, npoints = xy.shape[:2]
    
    # give multiple frames in a row the same noise for a subset of points
    if correlation_prob > 0:
        for f in range(1,nframes):
            
            pts_sub = np.random.uniform(size=(npoints,)) < correlation_prob
            noise[f, pts_sub] = noise[f-1, pts_sub]
    
    return xy + noise

def isolated_reflection_augmentation_old(xy, frame_prob=0.1):
    
    # Randomly pick some frames to be flipped
    flip = np.random.uniform(size=(len(xy))) < frame_prob
    flip = np.where(flip)[0]
    
    if len(flip) == 0:
        return xy, {}
    # for some frames, also include their neighbor,
    # to make contiguous chunks more common
    all_flips = []
    for f in flip:
        if np.random.uniform() > .5 and f+1 < len(xy):
            all_flips += [f, f+1]
        else:
            all_flips += [f]
    
    all_flips = list(np.sort(np.unique(all_flips)))
    
    # Group them so frames within a chunk can be flipped the same way
    runs = [[all_flips[0]]]
    for x in all_flips[1:]:
        if x == runs[-1][-1] + 1:
            runs[-1].append(x)
        else:
            runs.append([x])
    
    flips = []
    axes = []
    for run in runs:
        # randomly choose the axis to flip around for this run
        d = 0 if np.random.uniform() > .5 else 1
        for f in run:
            
            frame_com = np.nanmean(xy[f], axis=0)
            xy[f,:,d] = -xy[f,:,d] + 2 * frame_com[d]
            
            flips += [f]
            axes += [d]
    
    
    return xy, {'flips': flips, 'axes': axes}

def flip_handedness(xy_orig):
    xy = xy_orig.copy()
    # Swap left and right ear
    xy[2] = xy_orig[3]
    xy[3] = xy_orig[2]
    # Swap body left and body right
    xy[5] = xy_orig[7]
    xy[7] = xy_orig[5]
    # Swap left and right hip
    xy[8] = xy_orig[10]
    xy[10] = xy_orig[8]

    return xy
      
def isolated_reflection_augmentation(xy, frame_prob=0.1):
    
    # Randomly pick some frames to be flipped
    flip = np.random.uniform(size=(len(xy))) < frame_prob
    flip = np.where(flip)[0]
    
    if len(flip) == 0:
        return xy, {}
    # for some frames, also include their neighbor,
    # to make contiguous chunks more common
    all_flips = []
    for f in flip:
        if np.random.uniform() > 1/3 and f+1 < len(xy):
            all_flips += [f, f+1]
        else:
            all_flips += [f]
    
    all_flips = list(np.sort(np.unique(all_flips)))
    
    # Group them so frames within a chunk can be flipped the same way
    runs = [[all_flips[0]]]
    for x in all_flips[1:]:
        if x == runs[-1][-1] + 1:
            runs[-1].append(x)
        else:
            runs.append([x])
    
    flips = []
    axes = []
    for run in runs:
        
        # Spinal axis is treated as y-axis for the purpose of the algebra
        # most likely to reflect the y axis (mouse will face backward),
        # some probability of reflecting x (mouse faces forward but left/right are flipped).
        # This can change between runs but is constant within a run
        d = 1 if np.random.uniform() > .25 else 0
        flip_mat = np.eye(2)
        flip_mat[:,d] *= -1
        for f in run:
            
            # Build a matrix that reflects about the 'spine' axis, or it's perpendicular, depending on d
            spine_idx = [0,1,4,6,9,11]
            spine = xy[f, spine_idx]
            # the first and last non missing points in the spine will act as the axis
            notnan = np.where(~np.isnan(spine[:,0]))[0]
            if len(notnan) >= 2:
                
                front = spine[notnan[0]]
                back = spine[notnan[-1]]
                # Build the rotation that brings the y axis to the spine axis
                back2front = front - back
                back2front = back2front / np.linalg.norm(back2front)
                perp = np.array([back2front[1], -back2front[0]])
                rot = np.stack([perp, back2front], axis=1)
                
                # inverse rot -> flip -> rot gives reflection around the axis
                mat = rot @ flip_mat @ rot.T
                
                # center using the midpoint of the spine 
                # so the reflected image aligned translationally with the unreflected mouse
                xmin, xmax = np.nanmin(spine[:,0]), np.nanmax(spine[:,0])
                ymin, ymax = np.nanmin(spine[:,1]), np.nanmax(spine[:,1])
                trans = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
                
                # experimented with aligning new front with old back (nose ends up where tail was)
                # front_idx = spine_idx[notnan[0]]
                # back_idx = spine_idx[notnan[-1]]
                # 
                # flipped = xy[f] @ mat
                # new_front = flipped[f, front_idx]
                # trans = back - new_front
                # flipped += trans[None]
                # pltxy = flipped
                #xy[f] = flipped
            
            else:
                # If we can't form the matrix because of nans, just reflect around x or y axis,
                # center using the center of mass
                mat = flip_mat
                trans = np.nanmean(xy[f,:12], axis=0, keepdims=True)
            
            #frame_com = np.nanmean(xy[f,:12], axis=0, keepdims=True)
            # apply the reflection and swap left and right parts
            xy[f] = flip_handedness((xy[f] - trans) @ mat + trans)
            
            
            
            
            
            
            # pltxy = xy[f].copy()
            # pltxy = xy[f] @ mat
            # 
            # plt.clf()
            # plot_mouse_lines(pltxy, linecol='black')
            # plt.gca().set_aspect('equal')
            # plt.show()
            
            
            flips += [f]
            axes += [d]
    
    
    return xy, {'flips': flips, 'axes': axes}
       
    

def make_batch_old(
  train_data_list,
  bsize=16, nframes = 24, input_conf_thresh = 0.35, output_conf_thresh = 0.35,
  noise_scale_range = [.05,.5], jitter_scale_range = [0,.1], 
  device='cuda', dtype=torch.float32, return_batch_info=False
):
    
    
    xy_input_list = []
    xy_target_list = []
    input_missing_list = []
    scales = []
    total_iters = 0
    total_inner_iters = 0
    batch_info = []
    
    total_pts = nframes * 12
    
    # bsize = 100
    b=0
    iter_stats = []
    while True:
        
        
        # Select a random clip from a random trial
        trial_index = np.random.choice(len(train_data_list))
        xy_coodinates = train_data_list[trial_index]['xy']
        confidence = train_data_list[trial_index]['conf']
    
        fstart = np.random.choice(len(xy_coodinates) - nframes-1)
        fstop = fstart + nframes
        
        xy = xy_coodinates[fstart:fstop].copy()
        conf = confidence[fstart:fstop]
        
        # To delete points with low confidence,
        # we can apply different thresholds for input and output.
        # lower threshold for the input can keep more points so the network sees them, errors and all.
        # Higher threshold for the output means we're more careful about penalizing those points.
        xy_target = xy.copy()
        xy_target[conf < output_conf_thresh] = np.nan
        xy[conf < input_conf_thresh] = np.nan
        
        example_info = {'trial': trial_index, 'start': fstart, 'stop': fstop, 'raw_xy': xy.copy()}
        
        # initialize the missing mask. More points will be deleted through augmentation
        missing = np.isnan(xy[:,:,0])
        
        # skip examples that have too many missing target points
        missing_targets = np.isnan(xy_target[:,:12,0])
        num_missing = missing_targets.sum()
        too_many_missing = num_missing > total_pts * 0.8
        # print(num_missing / total_pts)
        # print(too_many_missing)
        
        if too_many_missing:
            continue
        
        
        # Apply half-plane deletion augmentation
        halfplane_delete_prob = 0.25
        if np.random.uniform() < halfplane_delete_prob:
            
            delete, iters, pt, line = delete_halfplane_augmentation(
              xy, missing, max_iters=10, allowed_deletions=0.8
            )
            missing = missing | delete
            
            example_info |= {'halfplane_pt': pt, 'halfplane_line': line}
        
        # Apply isolated point deletion augmentation
        isolated_delete_prob = 0.5
        if np.random.uniform() < isolated_delete_prob:
          
            delete, where = delete_isolated_pts_augmentation(xy, delete_prob = 0.05)
            missing = missing | delete
            example_info |= {'isolated_delete': where}
        
        # Apply permutation augmentation
        permute_prob = 0.75
        if np.random.uniform() < permute_prob:
            
            xy, missing, swaps = permute_augmentation(
              xy, missing, 
              swap_prob=0.5, reuse_prob=0.5, max_swaps=4, 
              swap_matrix=swap_matrix
            )
            example_info |= {'swaps': swaps}
        
        reflect_prob = 0.5
        if np.random.uniform() < reflect_prob:
            
            xy, flips = isolated_reflection_augmentation(xy, frame_prob=0.1)
            example_info |= flips
        
        # Measure the '2d' standard deviation of the non-missing points (excluding tail)
        # We want the noise to scale with the input
        core = xy[:, :12, :]
        valid = ~missing[:,:12]
        good_frames = valid.sum(axis=1) >= 4
        
        vx = np.nanvar(core[...,0], axis=1)
        vy = np.nanvar(core[...,1], axis=1)
        frame_std = np.sqrt(vx + vy)
        std = np.median(frame_std[good_frames])

        if np.isnan(std) or std == 0:
            continue
        
        # After we have the standard deviation, we can do noise augmentation.
        # Apply big noise with correlations to some points to simulate bad errors
        big_noise_prob = 0.5
        if np.random.uniform() < big_noise_prob:
            xy = noise_augmentation(xy, std, noise_scale_range, noise_prob=0.5, correlation_prob=0.5)
        
        # To simulate jitter, all points will get a small amount of uncorrelated noise
        jitter_prob = 0.5
        if np.random.uniform() < jitter_prob:
            xy = noise_augmentation(xy, std, jitter_scale_range, noise_prob=1, correlation_prob=0)
            
        
        #################################
        # Replace all the missing points with random coordinates
        xy[missing] = np.nan
        
        # Compute the center of mass for each frame, and interpolate for frames that are all nans
        com = np.nanmean(xy, axis=1)
        notnan_com = ~np.isnan(com[:,0])
        first = com[notnan_com][0]
        last = com[notnan_com][-1]
        com[0] = first
        com[-1] = last
        for d in [0,1]:
            com[:,d] = fill_nan_gaps(com[:,d])
        
        # Set missing points to the center of mass plus noise
        noise = np.random.normal(0, std, xy.shape)
        xy[missing] = (com[:,None,:] + noise)[missing]
        
        # add this example to the batch
        xy_input_list += [xy]
        xy_target_list += [xy_target]
        input_missing_list += [missing]
        scales += [std]
        batch_info += [example_info]
        
        b=b+1
        if b >= bsize:
            break
    
    xy_target = np.stack(xy_target_list)
    xy_input = np.stack(xy_input_list)
    input_missing = np.stack(input_missing_list)

    # Set nans to zero in the target 
    # nans would ruin the whole network at the loss function,
    # but since the loss uses a zero mask, we can give the targets any value
    isnan = np.isnan(xy_target)
    xy_target[isnan] = 0

    # Convert to torch tensors
    xy_target = torch.tensor(xy_target, device=device, dtype=dtype)
    xy_input = torch.tensor(xy_input, device=device, dtype=dtype)
    input_mask = torch.tensor(~input_missing, device=device, dtype=dtype)

    # Mask missing points for the loss function
    output_mask = torch.tensor(~isnan[...,0], dtype=dtype, device=device)

    scales = torch.tensor(scales, dtype=dtype, device=device)[:,None,None]
    
    if return_batch_info:
        return xy_input, xy_target, input_mask, output_mask, scales, batch_info
    
    return xy_input, xy_target, input_mask, output_mask, scales


def make_batch(
  train_data_list,
  bsize=16, nframes = 24, input_conf_thresh = 0.35, output_conf_thresh = 0.35,
  noise_scale_range = [.05,.5], jitter_scale_range = [0,.1], 
  device='cuda', dtype=torch.float32, return_batch_info=False
):
    
    
    xy_input_list = []
    xy_target_list = []
    input_missing_list = []
    scales = []
    total_iters = 0
    total_inner_iters = 0
    batch_info = []
    
    total_pts = nframes * 12
    
    # bsize = 100
    b=0
    iter_stats = []
    while True:
        
        
        # Select a random clip from a random trial
        trial_index = np.random.choice(len(train_data_list))
        xy_coodinates = train_data_list[trial_index]['xy']
        confidence = train_data_list[trial_index]['conf']
    
        fstart = np.random.choice(len(xy_coodinates) - nframes-1)
        fstop = fstart + nframes
        
        xy = xy_coodinates[fstart:fstop].copy()
        conf = confidence[fstart:fstop]
        
        # To delete points with low confidence,
        # we can apply different thresholds for input and output.
        # lower threshold for the input can keep more points so the network sees them, errors and all.
        # Higher threshold for the output means we're more careful about penalizing those points.
        xy_target = xy.copy()
        xy_target[conf < output_conf_thresh] = np.nan
        xy[conf < input_conf_thresh] = np.nan
        
        example_info = {'trial': trial_index, 'start': fstart, 'stop': fstop, 'raw_xy': xy.copy()}
        
        # initialize the missing mask. More points will be deleted through augmentation
        # missing = np.isnan(xy[:,:,0])
        
        # skip examples that have too many missing target points
        missing_targets = np.isnan(xy_target[:,:12,0])
        num_missing = missing_targets.sum()
        too_many_missing = num_missing > total_pts * 0.8
        # print(num_missing / total_pts)
        # print(too_many_missing)
        
        if too_many_missing:
            continue
        
        
        # Apply permutation augmentation
        permute_prob = 0.75
        if np.random.uniform() < permute_prob:
            
            xy, swaps = permute_augmentation(
              xy, 
              swap_prob=0.5, reuse_prob=0.5, max_swaps=4, 
              swap_matrix=swap_matrix
            )
            example_info |= {'swaps': swaps}
        
        # Apply reflection augmentation
        reflect_prob = 0.5
        if np.random.uniform() < reflect_prob:
            
            xy, flips = isolated_reflection_augmentation(xy, frame_prob=0.1)
            example_info |= flips
        
        
        # initialize the missing mask. More points will be deleted through augmentation
        # IMPORTANT: this happens after permutations so we don't mix up the missing mask
        missing = np.isnan(xy[...,0])
        
        
        # Apply half-plane deletion augmentation
        
        halfplane_delete_prob = 0.25
        if np.random.uniform() < halfplane_delete_prob:
            
            delete, iters, pt, line = delete_halfplane_augmentation(
              xy, missing, max_iters=10, allowed_deletions=0.8
            )
            missing = missing | delete
            
            example_info |= {'halfplane_pt': pt, 'halfplane_line': line}
        
        # Apply time chunk deletion augmentation
        time_chunk_delete_prob = 1/3
        if np.random.uniform() < time_chunk_delete_prob:
            
            delete, start_stop = delete_time_chunk_augmentation(xy, missing, lam=3)
            missing = missing | delete
            
            example_info |= {'chunk_delete': start_stop}
        
        # Apply isolated point deletion augmentation
        isolated_delete_prob = 0.5
        if np.random.uniform() < isolated_delete_prob:
          
            delete, where = delete_isolated_pts_augmentation(xy, delete_prob = 0.05)
            missing = missing | delete
            example_info |= {'isolated_delete': where}

        
        # Measure the '2d' standard deviation of the non-missing points (excluding tail)
        # We want the noise to scale with the input
        core = xy[:, :12, :]
        valid = ~missing[:,:12]
        good_frames = valid.sum(axis=1) >= 4
        
        vx = np.nanvar(core[...,0], axis=1)
        vy = np.nanvar(core[...,1], axis=1)
        frame_std = np.sqrt(vx + vy)
        std = np.median(frame_std[good_frames])

        if np.isnan(std) or std == 0:
            continue
        
        # After we have the standard deviation, we can do noise augmentation.
        # Apply big noise with correlations to some points to simulate bad errors
        big_noise_prob = 0.5
        if np.random.uniform() < big_noise_prob:
            xy = noise_augmentation(xy, std, noise_scale_range, noise_prob=0.5, correlation_prob=0.5)
        
        # To simulate jitter, all points will get a small amount of uncorrelated noise
        jitter_prob = 0.5
        if np.random.uniform() < jitter_prob:
            xy = noise_augmentation(xy, std, jitter_scale_range, noise_prob=1, correlation_prob=0)
            
        
        #################################
        # Replace all the missing points with random coordinates
        xy[missing] = np.nan
        
        # Compute the center of mass for each frame, and interpolate for frames that are all nans
        com = np.nanmean(xy, axis=1)
        notnan_com = ~np.isnan(com[:,0])
        first = com[notnan_com][0]
        last = com[notnan_com][-1]
        com[0] = first
        com[-1] = last
        for d in [0,1]:
            com[:,d] = fill_nan_gaps(com[:,d])
        
        # Set missing points to the center of mass plus noise
        noise = np.random.normal(0, std, xy.shape)
        xy[missing] = (com[:,None,:] + noise)[missing]
        
        if np.isnan(xy).sum() > 0:
          print('nan found')
          break
        
        
        # add this example to the batch
        xy_input_list += [xy]
        xy_target_list += [xy_target]
        input_missing_list += [missing]
        scales += [std]
        batch_info += [example_info]
        
        b=b+1
        if b >= bsize:
            break
    
    xy_target = np.stack(xy_target_list)
    xy_input = np.stack(xy_input_list)
    input_missing = np.stack(input_missing_list)

    # Set nans to zero in the target 
    # nans would ruin the whole network at the loss function,
    # but since the loss uses a zero mask, we can give the targets any value
    isnan = np.isnan(xy_target)
    xy_target[isnan] = 0

    # Convert to torch tensors
    xy_target = torch.tensor(xy_target, device=device, dtype=dtype)
    xy_input = torch.tensor(xy_input, device=device, dtype=dtype)
    input_mask = torch.tensor(~input_missing, device=device, dtype=dtype)

    # Mask missing points for the loss function
    output_mask = torch.tensor(~isnan[...,0], dtype=dtype, device=device)

    scales = torch.tensor(scales, dtype=dtype, device=device)[:,None,None]
    
    if return_batch_info:
        return xy_input, xy_target, input_mask, output_mask, scales, batch_info
    
    return xy_input, xy_target, input_mask, output_mask, scales


model_dim = 768
pointnet = PointCorrectionNet(
  frame_emb_dim=model_dim,
  mlp_middle_dim=model_dim,
  mix_dim=model_dim,
  max_frames=32
).to(device)

optimizer = torch.optim.Adam(pointnet.parameters(), lr=0.0001)
total_i = 0

losses = []

#save_path = os.path.join(small_models_folder, 'saved_pointnet_models/pointnet768_fixed_cleaning_weak_smoothness_test.pt')

save_path = os.path.join(small_models_folder, 'saved_pointnet_models/pointnet768_all_data.pt')
# checkpt = torch.load(save_path)
# pointnet.load_state_dict(checkpt['model_state_dict'])
# optimizer.load_state_dict(checkpt['optimizer_state_dict'])



part_weights = torch.tensor([2] + [1]*11 + [0.65,0.25], device=device, dtype=torch.float32)[None,None]

# reconstruction, const distance, smooth motion
loss_weights = torch.tensor((1, 1/25, 1/50), device=device, dtype=torch.float32)
dist_weights = None # TODO remove this completely


bsize = 1
optimizer.zero_grad()
bloss = 0
iters = 200*1000
tic = time.time()

for i in range(iters):
    
    if total_i < 3000:
        for param_group in optimizer.param_groups:
            lr = total_i / 3000 *  2e-4
            param_group['lr'] = lr
    
    context_size = 24 if np.random.uniform() < 0.75 else 32
    xy_input, xy_target, input_mask, target_mask, scales = make_batch(
      train_data_list, 
      bsize=16, nframes=context_size,
      input_conf_thresh = 0.35, output_conf_thresh = 0.65,
      noise_scale_range = [.05,.5], jitter_scale_range = [0,.1]
    )

    xy_out_list = pointnet(xy_input, input_mask)
    

    layer_losses = []
    for xy in xy_out_list:

      out_frames = xy.shape[1]
      target_frames = xy_target.shape[1]
      trim = (target_frames - out_frames) // 2
      target_trimmed = xy_target[:,trim:-trim]
      mask_trimmed = target_mask[:,trim:-trim]
      
      l = layer_loss(target_trimmed, xy, mask_trimmed, part_weights, dist_weights, scales)
      
      layer_losses += [torch.stack(l)]
    
    
    layer_losses = torch.stack(layer_losses) * loss_weights
    

    # Last layer is the most important, 6x weight
    loss = torch.mean(layer_losses) + layer_losses[-1].mean()

    if torch.isnan(loss):
      print('nan loss')
      break
    
    loss.backward()
    
    bloss += num(loss).item()

    if (i+1) % bsize == 0:
        
        cap = .25 if total_i > 1000 else 1
        m=torch.nn.utils.clip_grad_norm_(pointnet.parameters(), cap)

        optimizer.step()
        optimizer.zero_grad()
        
        lr = optimizer.param_groups[0]['lr']
        
        # Calculate a distance metric to print
        with torch.no_grad():
            xy = xy_out_list[-1]
            out_frames = xy.shape[1]
            target_frames = xy_target.shape[1]
            trim = (target_frames - out_frames) // 2
            target_trimmed = xy_target[:,trim:-trim]
            mask_trimmed = target_mask[:,trim:-trim]
            
            dists = (xy - target_trimmed).norm(dim=-1)
            dists[mask_trimmed < 0.5] = torch.nan
            
            dist = torch.nanmean(dists)

        
        # print the invididual loss terms for the last layer
        bloss = bloss / bsize
        reconstruction_loss = num(layer_losses[-1,0] / loss_weights[0])
        const_dist_loss = num(layer_losses[-1,1] / loss_weights[1])
        smooth_motion_loss = num(layer_losses[-1,2] / loss_weights[2])
        print(f'[{i}]:, loss: {bloss:.6f}, dist: {dist:.1f} px, const_dist: {const_dist_loss:.4f}, smooth: {smooth_motion_loss:.4f} grad: {m:.1f}')
        
        losses.append(bloss)
        bloss = 0
    
    total_i += 1
    
    # Print the loss curve
    if i % 100 == 0:
        
        plotloss = np.array(losses)
        if len(plotloss) > 50000:
          trim = int(len(plotloss) * 0.1)
          plotloss = plotloss[trim:]
        plotloss = np.log(plotloss)
        plotloss = blur(plotloss, window=500)
        plt.clf()
        plt.plot(range(len(plotloss)), plotloss)
        plt.show()
        #plot(plotloss)
        

        
        

    # Learning rate decay
    step = 25000
    if (i+1) % step == 0:
        for param_group in optimizer.param_groups:
              param_group['lr'] *= .95
              lr = param_group['lr']
              print(f"decreasing learning rate to {optimizer.param_groups[0]['lr']}")


    # Save a version occasionally
    if (i + 1) % 5000 == 0:

        checkpt = {
          'model_state_dict': pointnet.state_dict(),
          'optimizer_state_dict': optimizer.state_dict()
        }

        torch.save(checkpt, save_path)
    
    # Every so many iterations, replace one of the trials with a new one
    # in order to use the whole dataset continuously without loading it all at once
    if (i + 1) % 2500 == 0:
        
        replace = np.random.choice(len(train_data_list))
        while True:
            new_trial = np.random.choice(len(all_data_folders))
            data = read_trial_data(all_data_folders[new_trial])
            if data is not None:
              break
        
        train_data_list[replace] = data
        
        torch.cuda.empty_cache()
        gc.collect()


toc = time.time()
t = (toc - tic) / iters * 1000
print(f'{t:.2f} ms')




# Plotting code
#########################################################
xy_input, xy_target, input_mask, output_mask, scales, batch_info = make_batch(
  train_data_list,
  bsize=16, nframes=32,
  input_conf_thresh = 0.35, output_conf_thresh = 0.65,
  noise_scale_range = [.05,.5], jitter_scale_range = [0,.1],
  return_batch_info=True
)

xy_out_list = pointnet(xy_input, input_mask)


i=-1
b=0

i=-1
b=b+1


i=i+1

xy_out = num(xy_out_list[-1][b])
xy_in = num(xy_input[b])
xy_tar = num(xy_target[b])
mask_in = num(input_mask[b]).astype(np.bool_)
xy_tar[xy_tar == 0] = np.nan

(xmin, ymin), (xmax, ymax) = nanrange(np.stack([xy_in, xy_tar]), axis=(0,1,2))
rng = max(ymax-ymin, xmax-xmin)

plt.clf()
_=plt.xlim(xmin, xmin + rng)
_=plt.ylim(ymin, ymin + rng)
#plt.gca().set_aspect('equal')
plot_mouse_lines(xy_tar[i+3], 'black', lw=1, dotsize=10)
plot_mouse_lines(xy_in[i+3], 'red', lw=0.5, mask=mask_in[i+3])
plot_mouse_lines(xy_out[i], 'green', lw=0.5) if i < len(xy_out) else None
plt.gca().set_aspect('equal')
plt.text((xmin+xmax)/2, ymax - 10, str(i))

if True:
    pt = batch_info[b].get('halfplane_pt', np.full((2,),np.nan))
    line = batch_info[b].get('halfplane_line', np.full((2,),np.nan))
    _=plt.plot([pt[0], pt[0] + 10*line[0]], [pt[1], pt[1]+10*line[1]], color='blue')

    line = np.array([-line[1], line[0]])
    p0 = pt - 1000 * line
    p1 = pt + 1000 * line
    _=plt.plot([p0[0], p1[0]], [p0[1], p1[1]], linestyle=':', color='blue')

    mask = input_mask[b][i+3]
    swaps = batch_info[b].get('swaps', None)
    swaps = [] if swaps is None else swaps[i+3]
    for s in swaps:
        masked = '  masked' if mask[s[0]] == 0 and mask[s[1]] == 0 else ''
        print(part_names[s[0]] + ' <-> ' + part_names[s[1]] + masked)

    flips = batch_info[b].get('flips', None)
    axes = batch_info[b].get('axes', None)
    if flips is not None:
        print('flips')
        print(np.array(flips) - 3)
        print(axes)

plt.show()
i
