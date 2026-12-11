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
  coords_from_maps_topk, single_frame_MSE
)
from pointnet_architecture import PointCorrectionNet, layer_loss

device='cuda'



def read_trial_data(
  folder, clean=True, 
  conf_thresh = 0.35, high_conf_thresh = 0.5, vote_thresh = 0.05,
  max_iter = 25, stop_thresh = 1
):
    
    # part_names = [
    #   'nose', 'head_center', 'left_ear', 'right_ear', 'neck', 
    #   'body_left', 'body_center', 'body_right', 
    #   'hip_left', 'hip_center', 'hip_right', 
    #   'tail_base', 'tail_center', 'tail_tip'
    # ]
    # pid = {name: i for i, name in enumerate(part_names)}

    xyfile = os.path.join(folder, 'xy_coordinates.pkl')
    conffile = os.path.join(folder, 'confidence.pkl')
    if not os.path.exists(xyfile):
        return None
    
    with open(xyfile, 'rb') as file:
        xy_coordinates = pkl.load(file)
    with open(conffile, 'rb') as file:
        confidence = pkl.load(file)
    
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


def prep_input(xy_coordinates, confidence, f, model_frames, std, conf_thresh=0.35):
    
    # f=f+1
    start = f
    stop = start + model_frames
    xy = xy_coordinates[start:stop].copy()
    conf = confidence[start:stop].copy()
    
    
    # for i in range(len(conf)):
    #     print(list(conf[i]))
    #     print('')

    missing = (conf < conf_thresh) | np.isnan(xy[...,0])
    xy[missing] = np.nan
    
    # med_x = np.nanmedian(xy[:,:,0], axis=1)
    # med_y = np.nanmedian(xy[:,:,1], axis=1)
    # med_xy = np.stack([med_x, med_y], axis=1)
    # dist_med = np.linalg.norm(xy - med_xy[:,None], axis=-1)
    # dist_med > std * 2.5
    
    #std = np.sqrt(np.nanvar(xy[:,:,0]) + np.nanvar(xy[:,:,1]))
    noise = np.random.normal(0, std, xy.shape)
    
    
    num_present = (~missing[:,:12]).sum()
    num_per_frame = np.sum(~missing[:,:12], axis=1)
    num_valid_frames = (num_per_frame > 3).sum()
    #print(num_present < (model_frames * 3) or num_valid_frames < model_frames / 2)
    
    if num_present < (model_frames * 3) or num_valid_frames < model_frames / 2:
        return None, None, None
    
    com = np.nanmean(xy[:,:12], axis=1)
    notnan_com = ~np.isnan(com[:,0])
    validt = np.where(notnan_com)[0]
    t0,t1 = validt[0], validt[-1]
    gap0 = t0
    gap1 = model_frames - t1

    first = com[notnan_com][0]
    last = com[notnan_com][-1]
    
    dcom_dt = (last - first) / (t1 - t0)
    
    com[0] = first - dcom_dt * gap0
    com[-1] = last + dcom_dt * gap1
    for d in [0,1]:
        com[:,d] = fill_nan_gaps(com[:,d])
    
    xy[missing] = (com[:,None,:] + noise)[missing]
    
    xy_input = torch.tensor(xy, device='cuda', dtype=torch.float32)[None]
    input_mask = torch.tensor(~missing, device='cuda', dtype=torch.float32)[None]
    
    prop_present = num_present / model_frames / 14
    
    return xy_input, input_mask, prop_present





model_dim = 768
pointnet = PointCorrectionNet(
  frame_emb_dim=model_dim,
  mlp_middle_dim=model_dim,
  mix_dim=model_dim,
  max_frames=32
).to(device)


base_folder = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/pointnet/' + 
  'metrics_and_demos/small_comparison_models'
)

data_size = 5008
model_path = os.path.join(base_folder, f'saved_pointnet_models/pointnet768_{data_size}_examples.pt')
checkpt = torch.load(model_path)
pointnet.load_state_dict(checkpt['model_state_dict'])

vision_tracking = os.path.join(base_folder, f'inference_results/{data_size}/vision')
pointnet_results_folder = os.path.join(base_folder, f'inference_results/{data_size}/pointnet')

exp_folders = os.listdir(vision_tracking)

# include only trials that have labeled data
label_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/new_labeled_dataset/'
data = MouseData(
  label_base_folder,
  final_img_size=144,
  nframes_input=1,
  nframes_output=1,
  crop_type='keypoint'
)

labeled_trials = {(exp, trial, arena) for exp, trial, arena, frame in data.label_keys}


# temp
#exp_folders = [exp for exp in exp_folders if '5xFAD' not in exp]

for exp in exp_folders:
    
    exp_folder_vision = os.path.join(vision_tracking, exp)
    trials = os.listdir(exp_folder_vision)
    
    #exp_folder_video = os.path.join(video_base_folder, exp)
    exp_folder_pointnet = os.path.join(pointnet_results_folder, exp)
    try:
      os.mkdir(exp_folder_pointnet)
    except FileExistsError:
      print(f'{exp} folder already exists')
    
    
    for trial in trials:
        # trial = trials[7]
        print(exp, trial)
        trial_folder_vision = os.path.join(exp_folder_vision, trial)
        
        
        # remove this to run all data
        # tr, arena = trial_arena_from_name(trial)
        # if (exp, tr, arena) not in labeled_trials:
        #     continue
        
        
        save_name = trial + ' coordinates.pkl'
        save_path = os.path.join(exp_folder_pointnet, save_name)
        
        # if save_path not in bad_trials:
        #     continue
        
        print(save_path)
        # if save_name in os.listdir(exp_folder_pointnet):
        #     print('results for this trial already exist')
        #     continue
        
        # Read the video to plot images for sanity checking
        # vid_exp_folder = os.path.join(video_base_folder, exp)
        # vidfile = [
        #   f for f in os.listdir(vid_exp_folder)
        #   if trial_arena_from_name(f) == trial_arena_from_name(trial)
        # ][0]
        # vidfile = os.path.join(vid_exp_folder, vidfile)
        # vid = cv.VideoCapture(vidfile)

        
        data = read_trial_data(trial_folder_vision, clean=True, conf_thresh = 0.5)
        
        if data is None:
            continue
        
        xy_coordinates = data['xy']
        confidence = data['conf']
        
        # xy_coordinates = xy_coordinates.astype(np.float32)
        # confidence = confidence.astype(np.float32)
        # confidence[np.isnan(confidence)] = 0
        
        nframes = len(xy_coordinates)
        
        # Estimate the standard deviation of points in a 32 frame interval
        model_frames = 24
        sd_list = []
        for i in range(100):
            
            start = np.random.choice(nframes - model_frames)
            stop = start + model_frames
            xy = xy_coordinates[start:stop].copy()
            conf = confidence[start:stop]
            
            xy[conf < 0.5] = np.nan
            
            missing = np.isnan(xy[...,0])
            num_present = (~missing).sum()
            if num_present > (model_frames * 14 * 0.25):
                
                core = xy[:, :12, :]
                valid = ~missing[:,:12]
                good_frames = valid.sum(axis=1) >= 4
                
                vx = np.nanvar(core[...,0], axis=1)
                vy = np.nanvar(core[...,1], axis=1)
                frame_std = np.sqrt(vx + vy)
                std = np.median(frame_std[good_frames])
                
                sd_list.append(std)
            
        avg_std = np.nanmean(sd_list)
        
        
        accumulated_xy = np.full((nframes, 14, 2), 0.0, dtype=np.float32)
        sum_counter = np.full((nframes), 0.0, dtype=np.float32)
        tic = time.time()
        for f in range(nframes - model_frames):
            
            xy_input, input_mask, w = prep_input(xy_coordinates, confidence, f, model_frames, avg_std * 1)
            
            if xy_input is not None:
                with torch.no_grad():
                    xy_output = pointnet(xy_input, input_mask)
                xy_output = num(xy_output[-1][0])
                
                # i=i+1
                # fr = f + i
                # vid.set(cv.CAP_PROP_POS_FRAMES, fr+3)
                # ret, frame = vid.read()
                # frame = frame[...,0]
                # 
                # xy = xy_output[i]
                # 
                # plt.clf()
                # plt.imshow(frame, cmap='gray')
                # plot_mouse_lines(xy, linecol='red', lw=0.3)
                # plt.text(250,50, str(i) + ': ' + str(fr))
                # plt.show()

                start = f + 3
                stop = start + model_frames - 6
                accumulated_xy[start:stop] += xy_output * w
                sum_counter[start:stop] += w
            
            if f % 100 == 0:
                print('.', end = '',flush=True)
                if f % 1000 == 0:
                  print(f, end = '\n')
                  #gc.collect()
                  torch.cuda.empty_cache()
        
        toc = time.time()
        t = (toc - tic) 
        ft = t / (nframes-model_frames) * 1000
        minutes = t // 60
        seconds = int(t) % 60
        print(f'finished video in {minutes} minutes and {seconds} seconds ({ft:.2f} ms per frame)')

        toofew_pts = sum_counter < 1.5
        sum_counter[toofew_pts] = np.nan
        
        new_xy = accumulated_xy / sum_counter[:,None,None]
        
        
        save_path = os.path.join(exp_folder_pointnet, trial + ' coordinates.pkl')
        with open(save_path, 'wb') as file:
            pkl.dump(new_xy.astype(np.float16), file)













# Making videos


import cv2 as cv

base_folder = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/pointnet/' + 
  'metrics_and_demos/small_comparison_models'
)

data_size = 508
vision_tracking_folder = os.path.join(base_folder, f'inference_results/{data_size}/vision')
pointnet_results_folder = os.path.join(base_folder, f'inference_results/{data_size}/pointnet')


exp = '24hr_fast'
trial=1
arena=2

video_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_raw_data/videos/'
video_exp_folder = os.path.join(video_base_folder, exp)
vid_files = os.listdir(video_exp_folder)
vid_file = [f for f in vid_files if trial_arena_from_name(f) == (trial,arena)][0]
vid_file = os.path.join(video_exp_folder, vid_file)

# Read the pointnet tracking output
exp_pointnet_folder = os.path.join(pointnet_results_folder, exp)
tracking_files = os.listdir(exp_pointnet_folder)
pointnet_tracking_file = [f for f in tracking_files if trial_arena_from_name(f) == (trial,arena)][0]
pointnet_tracking_file = os.path.join(exp_pointnet_folder, pointnet_tracking_file)
pointnet_xy = load(pointnet_tracking_file).astype(np.float32)

# Read the raw vision output
exp_vision_folder = os.path.join(vision_tracking_folder, exp)
tracking_files = os.listdir(exp_vision_folder)
trial_folder = [f for f in tracking_files if trial_arena_from_name(f) == (trial,arena)][0]
trial_folder = os.path.join(exp_vision_folder, trial_folder)
data = read_trial_data(trial_folder, clean=False)
raw_xy = data['xy']
confidence = data['conf']
data = read_trial_data(trial_folder, clean=True)
cleaned_xy = data['xy']
# vision_tracking_file = os.path.join(trial_folder, 'xy_coordinates.pkl')
# with open(vision_tracking_file, 'rb') as file:
#     raw_xy = pkl.load(file)
#     raw_xy = raw_xy.astype(np.float32)
# vision_tracking_file = os.path.join(trial_folder, 'confidence.pkl')
# with open(vision_tracking_file, 'rb') as file:
#     confidence = pkl.load(file)


midp = np.mean(pointnet_xy, axis=1)
for d in [0,1]:
    midp[:,d] = fill_nan_gaps(midp[:,d])
    midp[:,d] = blur(midp[:,d], 5)


vid = cv.VideoCapture(vid_file)
height = int(vid.get(cv.CAP_PROP_FRAME_HEIGHT))
width = int(vid.get(cv.CAP_PROP_FRAME_WIDTH))
fps = vid.get(cv.CAP_PROP_FPS)
nframes = int(vid.get(cv.CAP_PROP_FRAME_COUNT))

vidname = 'pointnet_508_trial1.mp4'
output_vidpath = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/demos/' + vidname
fourcc = cv.VideoWriter_fourcc(*'mp4v')  # MP4 codec
output_size = 384
output_vid = cv.VideoWriter(output_vidpath, fourcc, fps, (output_size, output_size), isColor=True)

crop_width = 144

start_f = 40000
end_f = min(start_f + 5000, nframes)
_ = vid.set(cv.CAP_PROP_POS_FRAMES, start_f)
for f in range(start_f, end_f):
    
    # _ = vid.set(cv.CAP_PROP_POS_FRAMES, f)
    ret, full_frame = vid.read()
    if not ret:
      break
    
    # f = np.random.choice(nframes)
    # _ = vid.set(cv.CAP_PROP_POS_FRAMES, f)
    # ret, full_frame = vid.read()
    # 
    # xy_white = pointnet_xy[f]
    # xy_red = raw_xy[f]
    # 
    # if not np.isnan(midp[f,0]):
    #     plt.clf()
    #     plt.imshow(full_frame[...,0], cmap='gray')
    #     plot_mouse_lines(xy_red, linecol='red')
    #     plt.show()
    
    if np.isnan(midp[f,0]):
        continue
    
    
    
    frame, xy_shift = extract_padded_crop(full_frame[...,0], midp[f], crop_width)
    
    xy_white = pointnet_xy[f].copy() - xy_shift
    xy_red = raw_xy[f].copy() - xy_shift
    #xy_red[confidence[f] < 0.5] = np.nan
    
    red_mask = ~np.isnan(cleaned_xy[f,:,0])
    

    dpi=100
    fig = plt.figure(figsize=(output_size / dpi, output_size / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])      # axes fills entire figure
    _=ax.imshow(frame, cmap='gray')
    _=ax.set_axis_off()
    _=ax.set_xlim(0, crop_width)
    _=ax.set_ylim(crop_width, 0)
    
    
    plot_mouse_lines(xy_red, linecol='red', mask=red_mask)
    plot_mouse_lines(xy_white, linecol='white')
    
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[...,:3]
    bgr = rgb[...,::-1]
    
    # plt.clf()
    # plt.imshow(rgb)
    # plt.show()
    
    output_vid.write(bgr)
    
    plt.close(fig)


    if f % 100 == 0:
      print(f)
      gc.collect()

output_vid.release()



