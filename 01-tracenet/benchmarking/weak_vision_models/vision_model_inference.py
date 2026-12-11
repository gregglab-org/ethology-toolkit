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
import pickle as pkl

small_models_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/pointnet/metrics_and_demos/small_comparison_models/'
sys.path.append(small_models_folder)

from vision_architecture import SimpleConvModel
from mouse_data_utils import (
  blur, find_nan_gaps, lerp, fill_nan_gaps, num, nanrange,
  read_DLC_label_csv, trial_arena_from_name,
  get_arena_circle, get_tunnel_center,
  count_parameters,
  plot_mouse_lines,
  extract_padded_crop,
  coords_from_maps_topk, single_frame_MSE
)

device = 'cuda'

# choose a model size
train_size = '5008'

# Load the localizer and keypoint models
localizer_save_path = os.path.join(small_models_folder, f'saved_vision_models/localizer_{train_size}.pt')
keypoint_save_path = os.path.join(small_models_folder, f'saved_vision_models/keypoint_{train_size}.pt')

localizer_model = SimpleConvModel(
  nparts=1, filters = 16, rate = 1.5, nblocks = 4
).to(device)
checkpt = torch.load(localizer_save_path)
localizer_model.load_state_dict(checkpt['model_state_dict'])


keypoint_model = SimpleConvModel(
  nparts=14, filters = 24, rate = 1.5, nblocks = 4
).to(device)
checkpt = torch.load(keypoint_save_path)
keypoint_model.load_state_dict(checkpt['model_state_dict'])


video_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_raw_data/videos/'
landmark_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/new_labeled_dataset/landmark_labels/'
results_base_folder = os.path.join(small_models_folder, f'inference_results/{train_size}')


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



# data = MouseData(
#   label_base_folder,
#   final_img_size=144,
#   nframes_input=1,
#   nframes_output=1,
#   crop_type='keypoint'
# )
# label_trials = {(exp, trial, arena) for exp, trial, arena, frame in data.label_keys}



for exp in experiment_folders:
    
   
    # exp = experiment_folders[0]
    arena_type = 'metabolic' if '24hr' in exp or '72hr' in exp else '5xFAD'
    
    vision_results_folder = os.path.join(results_base_folder, 'vision')
    exp_results_folder = os.path.join(vision_results_folder, exp)
    exp_video_folder = os.path.join(video_base_folder, exp)
    videos = os.listdir(exp_video_folder)
    
    try:
      os.mkdir(exp_results_folder)
    except FileExistsError:
      print(f"Directory for {exp} already exists.")
    
    
    for trial in videos:
        
        # trial = videos[0]
        print(exp, trial)
        
        # # remove this to run all data
        # tr, arena = trial_arena_from_name(trial)
        # if (exp, tr, arena) not in label_trials:
        #     continue
        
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
        
        # _ = vid.set(cv.CAP_PROP_POS_FRAMES, 0)
        midp_trajectory = np.full((total_frames, 2), np.nan)
        for f in range(total_frames):
            
            ret, frame_full = vid.read()
            if not ret:
              break
            
            # All frames are cropped to 128x128, using the arena landmarks to center the crop
            frame, xy_shift = extract_padded_crop(frame_full[...,0], center, localizer_crop_size)
            frame = cv.resize(frame, (128,128))
            
            x = torch.tensor(frame[None,None], device=device, dtype=torch.float32)
            x = x / 255
            
            # Run the model, and read out the coordinates from the maps.
            # The localizer model only has one output channel, 
            # so k_guesses=14 gets all parts in no particular order
            with torch.no_grad():
                y = localizer_model(x)
                coords, conf = coords_from_maps_topk(y, wsize=3, k_guesses=14)
            
            coords = num(coords[0,0])
            conf = num(conf[0,0])
            
            # Exclude points under a high confidence threshold
            coords[conf < 0.25] = np.nan
            # Exclude points that are major outliers 
            med = np.nanmedian(coords, axis=0, keepdims=True)
            dist_from_com = np.linalg.norm(med - coords, axis=1)
            coords[dist_from_com > 40] = np.nan
            
            # plt.clf()
            # plt.imshow(frame, cmap='gray')
            # plt.scatter(coords[:,0], coords[:,1])
            # plt.show()
            
            # rescale the coords to match the original image size
            coords = coords / localizer_size_ratio + xy_shift
            
            (xmin, ymin), (xmax, ymax) = nanrange(coords, axis=0)
            midp = np.array([(xmax+xmin)/2, (ymax+ymin)/2])
            
            midp_trajectory[f] = midp
            
            if f % 25 == 0:
              print('.', end='')
              if f % 1000 == 0:
                print(f)
            
        
        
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
        
        
        # f=5000
        # _ = vid.set(cv.CAP_PROP_POS_FRAMES, f)
        # ret, frame = vid.read()
        # plt.clf()
        # plt.imshow(frame[...,0], cmap='gray')
        # pltx = midp_trajectory[f]
        # plt.scatter(pltx[0], pltx[1], color='red')
        # plot_mouse_lines(xy_trajectory[f], linecol='red')
        # plt.show()

        
        
        
        # --- Keypoint inference ---
        xy_trajectory = np.full((total_frames, 14, 2), np.nan)
        confidence = np.full((total_frames, 14), np.nan)
        
        
        _ = vid.set(cv.CAP_PROP_POS_FRAMES, 0)
        for f in range(total_frames):
            
            if f % 25 == 0:
              print('.', end='')
              if f % 1000 == 0:
                print(f)
            
            
            ret, frame_full = vid.read()
            if not ret:
              break
            
            # Midpoint inferred by the localizer model
            midp = midp_trajectory[f]
            if np.isnan(midp).any():
                continue
            
            frame, xy_shift = extract_padded_crop(frame_full[...,0], midp, keypoint_crop_size)
            frame = cv.resize(frame, (144, 144))
            
            x = torch.tensor(frame[None,None], device=device, dtype=torch.float32)
            x = x / 255
            
            with torch.no_grad():
                y = keypoint_model(x)
                coords, conf = coords_from_maps_topk(y, wsize=15, k_guesses=1)
        
            coords = num(coords[0,:,0])
            conf = num(conf[0,:,0])
            
            # pltcoords = coords.copy()
            # pltcoords[conf < 0.25] = np.nan
            # plt.clf()
            # plt.imshow(frame, cmap='gray')
            # plot_mouse_lines(pltcoords, linecol='red')
            # plt.show()
            
            coords = coords / keypoint_size_ratio + xy_shift
            
            xy_trajectory[f] = coords
            confidence[f] = conf
            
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
