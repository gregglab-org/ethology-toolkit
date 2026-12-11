# reticulate::use_condaenv(condaenv = 'pytorch_env', required = T)

import torch
import numpy as np
import pandas as pd
import time
import gc
import matplotlib.pyplot as plt
import sys
import os
import cv2 as cv
from collections import deque
import pickle as pkl

sys.path.append("C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/vision_model/")


from localizer.localizer_architecture import LocalizerMultiframeModel, coords_from_maps_topk
from keypoint.keypoint_architecture import KeypointMultiframeModel
from utils import (
  num, nanrange,
  blur, find_nan_gaps, lerp, fill_nan_gaps,
  count_parameters,
  plot_mouse_lines,
  plot, 
  read_DLC_label_csv, trial_arena_from_name, get_arena_circle, get_tunnel_center
  
)

def extract_padded_crop(image, center_xy, crop_width):
        
    height_orig, width_orig = image.shape
    image_crop = np.zeros((crop_width, crop_width))
    xstart = int(center_xy[0] - crop_width / 2)
    ystart = int(center_xy[1] - crop_width / 2)
    xend = xstart + crop_width
    yend = ystart + crop_width
    
    xy_shift = (xstart, ystart)
    
    target_xstart = -min(xstart, 0)
    target_xend = crop_width - max(xend - width_orig, 0)
    target_ystart = -min(ystart, 0)
    target_yend = crop_width - max(yend - height_orig, 0)
    
    xstart, ystart = max(xstart, 0), max(ystart, 0)
    xend, yend = min(xend, width_orig), min(yend, height_orig)
    
    image_crop[target_ystart:target_yend, target_xstart:target_xend] = image[ystart:yend, xstart:xend]
    
    return image_crop, xy_shift

torch.set_float32_matmul_precision('high')
device='cuda'

localizer_save_path = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/' + 
  'vision_model/saved_models/localizer.pt'
)
keypoint_save_path = (
  'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/' + 
  'vision_model/saved_models/keypoint.pt'
)

localizer_model = LocalizerMultiframeModel().to(device)
checkpt = torch.load(localizer_save_path)
localizer_model.load_state_dict(checkpt['model_state_dict'])

keypoint_model = KeypointMultiframeModel().to(device)
checkpt = torch.load(keypoint_save_path)
keypoint_model.load_state_dict(checkpt['model_state_dict'])


video_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_raw_data/videos/'
results_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/tracking_results/raw_vision/'
landmark_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/new_labeled_dataset/landmark_labels/'

experiment_folders = os.listdir(video_base_folder)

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
        

experiment_folders = [exp for exp in experiment_folders if '5xFAD' not in exp]

for exp in experiment_folders:
    # exp = experiment_folders[0]
    arena_type = 'metabolic' if '24hr' in exp or '72hr' in exp else '5xFAD'
    
    exp_results_folder = os.path.join(results_base_folder, exp)
    exp_video_folder = os.path.join(video_base_folder, exp)
    videos = os.listdir(exp_video_folder)
    
    try:
      os.mkdir(exp_results_folder)
    except FileExistsError:
      print(f"Directory for {exp} already exists.")
    
    
    for trial in videos:
        
        # trial = videos[0]
        print(exp, trial)
        
        
        
        result_folder = os.path.join(exp_results_folder, trial.replace('.mp4',''))
        try:
          os.mkdir(result_folder)
        except FileExistsError:
          
          if len(os.listdir(result_folder)) > 0:
              print(f"results for {exp} {trial} already exists.")
              continue
        
        tic = time.time()
        
        # Load the video
        video_path = os.path.join(exp_video_folder, trial)
        vid = cv.VideoCapture(video_path)
                
        total_frames = int(vid.get(cv.CAP_PROP_FRAME_COUNT))
        fps = vid.get(cv.CAP_PROP_FPS)
        width = int(vid.get(cv.CAP_PROP_FRAME_WIDTH))
        height = int(vid.get(cv.CAP_PROP_FRAME_HEIGHT))
        frame_size = (width, height)
        
        # get the important landmark coordinates
        trial, arena = trial_arena_from_name(trial)
        landmark_key = (exp, trial, arena)
        
        if landmark_key not in landmark_labels.keys():
            print(landmark_key, 'does not have arena labels')
            continue
        
        center, radius = get_arena_circle(landmark_labels[landmark_key])
        tunnel_center = get_tunnel_center(landmark_labels[landmark_key], arena_type)
        # Use the landmarks to determine crop sizes for the localizer and keypoint models
        localizer_crop_size = int(radius * 2 * 1.15)
        keypoint_crop_size = int(radius * 1.1)
        localizer_size_ratio = 128 / localizer_crop_size
        keypoint_size_ratio = 144 / keypoint_crop_size
        


        # _ = vid.set(cv.CAP_PROP_POS_FRAMES, 1923)
        # f = 1922
        
        # --- Localizer inference ---
        # Scan through the video with the localizer model to get a basic one-point trajectory.
        # This will be used to take a crop for the keypoint model in the next loop
        frames_deque = deque(maxlen=3) # double ended queue that collects frames in groups of 3
        midp_trajectory = np.full((total_frames, 2), np.nan)
        
        _ = vid.set(cv.CAP_PROP_POS_FRAMES, 0)
        for f in range(total_frames):
            
            # f=f+1
            # ret, frame_full = vid.read()
            # frame, xy_shift = extract_padded_crop(frame_full[...,0], center, localizer_crop_size)
            # frame = cv.resize(frame, (128,128))
            # frames_deque.append(frame)
            
            ret, frame_full = vid.read()
            if not ret:
              break
            
            # All frames are cropped to 128x128, using the arena landmarks to center the crop
            frame, xy_shift = extract_padded_crop(frame_full[...,0], center, localizer_crop_size)
            frame = cv.resize(frame, (128,128))
            
            frames_deque.append(frame)
        
            
            if len(frames_deque) < 3:
              continue
            
            # The deque always holds 3 frames. Convert them to a single torch tensor for the network
            x = np.array(frames_deque)
            x = torch.tensor(x[None,None], device=device, dtype=torch.float32)
            x = x / 255
            
            # Run the model, and read out the coordinates from the maps.
            # The localizer model only has one output channel, 
            # so k_guesses=14 gets all parts in no particular order
            with torch.no_grad():
                y = localizer_model(x)
                coords, conf = coords_from_maps_topk(y[:,:,0], wsize=3, k_guesses=14)
            
            coords = num(coords[0,0])
            conf = num(conf[0,0])
            
            # Exclude points under a high confidence threshold
            coords[conf < 0.5] = np.nan
            # Exclude points that are major outliers 
            med = np.nanmedian(coords, axis=0, keepdims=True)
            dist_from_com = np.linalg.norm(med - coords, axis=1)
            coords[dist_from_com > 40] = np.nan
            
            # plt.clf()
            # plt.imshow(frames_deque[1], cmap='gray')
            # plt.scatter(coords[:,0], coords[:,1], s=0.4)
            # plt.show()
        
            coords = coords / localizer_size_ratio + xy_shift
            
            (xmin, ymin), (xmax, ymax) = nanrange(coords, axis=0)
            midp = np.array([(xmax+xmin)/2, (ymax+ymin)/2])
            
            # plt.clf()
            # plt.imshow(frame_full[...,0], cmap='gray')
            # plt.scatter(coords[:,0], coords[:,1], s=0.4)
            # plt.scatter(midp[0], midp[1])
            # plt.show()
            
            
            midp_trajectory[f-1] = midp
            
            if f % 25 == 0:
              print('.', end='')
              if f % 1000 == 0:
                print(f)
                
        
        # f=5000
        # _ = vid.set(cv.CAP_PROP_POS_FRAMES, f)
        # ret, frame = vid.read()
        # plt.clf()
        # plt.imshow(frame[...,0], cmap='gray')
        # pltx = midp_trajectory[f]
        # plt.scatter(pltx[0], pltx[1], color='red')
        # plt.show()
        
        
        
        
        # f=10150
        # midp2 = midp_trajectory.copy()
        
        # --- Smooth and correct the localizer trajectory ---
        
        # If there are any small gaps of nans, linearly interpolate them
        for d in range(2):
            midp_trajectory[:,d] = fill_nan_gaps(midp_trajectory[:,d], max_len=10)
        
        # Remaining nans are assumed to be in the tunnel
        missing_mouse = np.isnan(midp_trajectory[:,0])
        midp_trajectory[missing_mouse] = np.array(tunnel_center)
        
        # where the trajectory differs too much from a highly blurred version,
        # some points probably teleported and they should be deleted
        big_blur = np.full_like(midp_trajectory, np.nan)
        for d in range(2):
            big_blur[:,d] = blur(midp_trajectory[:,d], window=30)
        
        dist = np.linalg.norm(midp_trajectory - big_blur, axis=1)
        midp_trajectory[dist > 25] = np.nan
        
        # Interpolate any newly created nan gaps
        for d in range(2):
            midp_trajectory[:,d] = fill_nan_gaps(midp_trajectory[:,d], max_len=25)
        
        # --- Keypoint inference ---
        xy_trajectory = np.full((total_frames, 14, 2), np.nan)
        confidence = np.full((total_frames, 14), np.nan)
        
        nframes_k = 17
        halfw = nframes_k // 2
        _ = vid.set(cv.CAP_PROP_POS_FRAMES, 0)
        frames_deque = deque(maxlen=nframes_k) # double ended queue that collects frames in groups of 17
        tic = time.time()
        for f in range(total_frames):
            
            
            # f=f+1
            # ret, frame = vid.read()
            # frames_deque.append(frame[...,0])
            
            
            ret, frame = vid.read()
            if not ret:
              break
            
            frames_deque.append(frame[...,0])
            
            if f % 25 == 0:
              print('.', end='')
              if f % 1000 == 0:
                print(f)
            
            if len(frames_deque) < nframes_k:
              continue
            
            # Midpoint inferred by the localizer model
            window_midp = midp_trajectory[f-nframes_k+1:f+1]
            midp = window_midp[halfw]
            if np.isnan(midp).any():
                midp = np.nanmean(window_midp, axis=0)
            
            if np.isnan(midp).any():
                continue
            
            # Extract a crop around the midpoint
            input_frames = []
            for frame in frames_deque:
                frame, xy_shift = extract_padded_crop(frame, midp, keypoint_crop_size)
                frame = cv.resize(frame, (144, 144))
                input_frames += [frame]
            
            x = np.array(input_frames)
            x = torch.tensor(x[None,None], device=device, dtype=torch.float32)
            x = x / 255
            
            # Run the model, and read out the coordinates from the maps
            with torch.no_grad():
                y = keypoint_model(x)
                coords, conf = coords_from_maps_topk(y[:,:,0], wsize=15, k_guesses=1)
        
            coords = num(coords[0,:,0])
            conf = num(conf[0,:,0])
            
            # pltcoords = coords.copy()
            # pltcoords[conf < 0.5] = np.nan
            # plt.clf()
            # plt.imshow(input_frames[halfw], cmap='gray')
            # plot_mouse_lines(pltcoords, linecol='red')
            # plt.show()
            
            coords = coords / keypoint_size_ratio + xy_shift
            
            xy_trajectory[f - halfw] = coords
            confidence[f - halfw] = conf
        
        toc = time.time()
        total = toc - tic
        t = total / total_frames
        minutes = int(total / 60)
        seconds = int(total % 60)
        print(f'finished video in {minutes} minutes and {seconds} seconds ({t * 1000:.1f} ms per frame)')
        
        
        
        xy_save_path = os.path.join(result_folder, 'xy_coordinates.pkl')
        conf_save_path = os.path.join(result_folder, 'confidence.pkl')
        with open(xy_save_path, 'wb') as file:
          pkl.dump(xy_trajectory.astype(np.float16), file)
        with open(conf_save_path, 'wb') as file:
          pkl.dump(confidence.astype(np.float16), file)




f=4940
f=f+10
_ = vid.set(cv.CAP_PROP_POS_FRAMES, f)
ret, frame = vid.read()

midp = midp_trajectory[f]
coords = xy_trajectory[f].copy()
conf = confidence[f]
coords[conf < 0.25] = np.nan

plt.clf()
plt.imshow(frame[...,0], cmap='gray')
plot_mouse_lines(coords, linecol='red', lw=0.3)
plt.scatter(midp[0], midp[1])
plt.text(250, 50, str(f))
plt.show()

coords[:,1]*=-1
plt.clf()
plot_mouse_lines(coords, linecol='red', lw=0.75)
plt.gca().set_aspect('equal')
plt.show()


from matplotlib.colors import LinearSegmentedColormap



start_f=4980

i=i+1
f = start_f + i
window = range(start_f, start_f + 5)
window_coords = xy_trajectory[window].copy()

sd = np.sqrt(sum(np.var(window_coords, axis=(0,1)))) / 10
noise = np.random.normal(0, sd, window_coords.shape)
mask = np.random.uniform(0,1, noise.shape[:2]) > .25
noise[mask] = 0
window_coords += noise

n = len(window)
reds_to_blues = LinearSegmentedColormap.from_list("redblue", ["blue", "red"], N=n)
colors = [reds_to_blues(i) for i in np.linspace(0,1,n)]

plt.clf()
for i in range(len(window)):
    linew = (i+1) / len(window) * 2
    coords = window_coords[i]
    plot_mouse_lines(coords, linecol=colors[i], lw=linew)


plt.gca().set_aspect('equal')
plt.show()

























