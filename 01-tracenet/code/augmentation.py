"""
augmentation.py -- makes TRACE-net training batches from cleaned tracks.

Each training example is a clip of consecutive frames from one session. The TARGET is the cleaned
track (points with confidence >= output_conf_thresh). The INPUT is the same clip, made worse in ways
the vision model gets things wrong, so the network learns to undo them:
  - permute_augmentation: swap the identities of pairs of points (e.g. left/right ear), sometimes
    for several frames in a row (75% of examples);
  - isolated_reflection_augmentation: mirror the body in a few frames, about its spine or across
    it (50% of examples);
  - deletions: everything on one side of a random line (occlusion, 25%), a short run of whole
    frames (1/3), scattered single points (50%);
  - noise: large errors on some points, correlated over frames (50%), and small jitter on all
    points (50%); both scaled to the body's size;
  - missing points are filled with the frame's centre of mass plus noise, and flagged as missing.

Adapted from ../original_code/pointnet_training.py (the code used for the paper). The functions are the original ones; only
these changed: the keypoint-specific parts come from tracenet_settings.py (core points instead of
"the first 12", spine points, left/right pairs, swap probabilities), and older unused versions of
two functions (the "_old" ones) are not included. With the default settings the batches are
identical to the original.
"""

import numpy as np
import torch
import tracenet_settings as S
from tracenet_utils import fill_nan_gaps

# Pairs of points that may be swapped, and how likely each is (from tracenet_settings.py)
SWAP_MATRIX = S.swap_matrix()


def delete_halfplane_augmentation(xy, missing=None, max_iters=10, allowed_deletions=0.8):
    
    if missing is None:
        missing = np.isnan(xy[...,0])
    
    # We need to keep a count of the missing core points (excluding free points such as the tail)
    # so we don't delete too many
    num_missing = missing[:,S.CORE_INDEX].sum()
    total_pts = len(xy) * len(S.CORE)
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
        num_below_line = below_line[:,S.CORE_INDEX].sum()
        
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
    
    # We need to keep a count of the missing core points (excluding free points such as the tail)
    # so we don't delete too many
    non_missing = ~(missing[:,S.CORE_INDEX])
    num_missing = missing[:,S.CORE_INDEX].sum()
    nframes = len(xy)
    total_pts = nframes * len(S.CORE)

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
                    pair = np.random.choice(range(xy.shape[1]), 2, replace=False)
                    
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


def flip_handedness(xy_orig):
    xy = xy_orig.copy()
    # Swap each left/right pair (from config.yaml; ours: ears, body sides, hips)
    for left, right in S.LEFT_RIGHT_PAIRS:
        xy[left] = xy_orig[right]
        xy[right] = xy_orig[left]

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
            spine_idx = S.SPINE_IDX   # midline points, front to back (tracenet_settings.SPINE)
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
                trans = np.nanmean(xy[f,S.CORE_INDEX], axis=0, keepdims=True)
            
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


def make_batch(
  train_data_list,
  bsize=16, nframes = 24, input_conf_thresh = 0.35, output_conf_thresh = 0.35,
  noise_scale_range = [.05,.5], jitter_scale_range = [0,.1], 
  device='cuda', dtype=torch.float32, return_batch_info=False, raw_input_fraction=0
):
    # train_data_list: one dict per session with 'xy' (frames x keypoints x 2), 'conf' (frames x keypoints)
    # and optionally 'clean_mask' (frames x keypoints, True = removed by heuristic cleaning). With a
    # clean_mask, 'xy' holds the raw coordinates; without one, 'xy' is already cleaned (original format).
    #
    # raw_input_fraction (new): fraction of clips whose INPUT keeps the points that cleaning removed
    # (raw vision values, still only points with confidence >= input_conf_thresh), so the network also
    # sees real vision mistakes. TARGETS are always cleaned. 0 = inputs always cleaned, the original
    # behaviour (no extra random draws, so batches are identical to the original).
    
    
    xy_input_list = []
    xy_target_list = []
    input_missing_list = []
    scales = []
    total_iters = 0
    total_inner_iters = 0
    batch_info = []
    
    total_pts = nframes * len(S.CORE)
    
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
        
        # Raw or cleaned input for this clip (new; see raw_input_fraction above)
        clean_mask = train_data_list[trial_index].get('clean_mask')
        use_raw = raw_input_fraction > 0 and np.random.uniform() < raw_input_fraction
        xy_raw = None
        if clean_mask is not None:
            if use_raw:
                xy_raw = xy.copy()
                xy_raw[conf < input_conf_thresh] = np.nan
            xy[clean_mask[fstart:fstop]] = np.nan     # the cleaned clip
        
        # To delete points with low confidence,
        # we can apply different thresholds for input and output.
        # lower threshold for the input can keep more points so the network sees them, errors and all.
        # Higher threshold for the output means we're more careful about penalizing those points.
        xy_target = xy.copy()
        xy_target[conf < output_conf_thresh] = np.nan
        xy[conf < input_conf_thresh] = np.nan
        
        # With a raw input, the body size (below) is measured on the cleaned clip, so wildly wrong raw
        # points don't inflate it; the input itself is the raw clip
        xy_clean_input = None
        if xy_raw is not None:
            xy_clean_input = xy
            xy = xy_raw
        
        example_info = {'trial': trial_index, 'start': fstart, 'stop': fstop, 'raw_xy': xy.copy(),
                        'raw_input': xy_raw is not None}
        
        # initialize the missing mask. More points will be deleted through augmentation
        # missing = np.isnan(xy[:,:,0])
        
        # skip examples that have too many missing target points
        missing_targets = np.isnan(xy_target[:,S.CORE_INDEX,0])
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
              swap_matrix=SWAP_MATRIX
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

        
        # Measure the '2d' standard deviation of the non-missing core points (excluding free points
        # such as the tail). We want the noise to scale with the input
        core = xy[:, S.CORE_INDEX, :]
        valid = ~missing[:,S.CORE_INDEX]
        if xy_clean_input is not None:
            # raw input: measure on the cleaned clip instead (before synthetic errors)
            core = xy_clean_input[:, S.CORE_INDEX, :]
            valid = ~np.isnan(core[...,0])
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
