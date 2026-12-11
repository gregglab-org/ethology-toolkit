
import torch
import cv2 as cv
import numpy as np
import pandas as pd
import os
from collections import defaultdict
import random
from torch.utils.data import Dataset, DataLoader
from mouse_data_utils import (
  read_DLC_label_csv, 
  read_label_csv, 
  get_arena_circle, 
  nanrange, 
  trial_arena_from_name,
  sample_affine_augmentation,
  extract_padded_crop,
  labels_to_14_channels
)

class MouseMultiFrameDataset(Dataset):
    def __init__(
      self,
      label_base_folder,
      final_img_size,
      nframes_input,
      nframes_output,
      crop_type = 'keypoint',
      augment=True
    ):
        
        
        # "experiment" refers to 5xFAD, 24hr fast, 72hr fast, or refed.
        # Could later be extended to include neuropixel
        key_point_base_folder = os.path.join(label_base_folder, 'finished_labels')
        experiment_folders = os.listdir(key_point_base_folder)
        
        # Read the landmark labels and organize them in a dictionary.
        # The keys are (experiment name, trial, arena)
        # Each element is a pandas dataframe with rows x and y, columns indexed by landmark names
        landmark_labels = {}
        for exp in experiment_folders:
            landmark_folder = os.path.join(label_base_folder, 'landmark_labels/' + exp)
            csv_file = [file for file in os.listdir(landmark_folder) if '.csv' in file][0]
            csv_file = os.path.join(landmark_folder, csv_file)
            
            xcoords, ycoords, arena_names = read_DLC_label_csv(csv_file)
            
            trial_arena = [trial_arena_from_name(name) for name in arena_names]
            
            for i, (trial, arena) in enumerate(trial_arena):
                
                landmark_labels[(exp, trial, arena)] = pd.concat([
                  xcoords.iloc[i],
                  ycoords.iloc[i]
                ], axis=1).T
        
        
        # List of tuples (experiment, path to folder of keypoint labels for that experiment)
        exp_and_paths = [
          (exp, os.path.join(label_base_folder, 'finished_labels/' + exp)) for exp in experiment_folders
        ]
        # Add the old labels, which are all 5xFAD, but live in a different place
        exp_and_paths += [('5xFAD', os.path.join(label_base_folder, 'old_labeled_data'))]
        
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
        
        
        self.keypoint_labels = keypoint_labels
        self.landmark_labels = landmark_labels
        self.label_keys = list(keypoint_labels.keys())
        self.final_img_size = final_img_size
        self.nframes_input = nframes_input
        self.nframes_output = nframes_output
        self.crop_type = crop_type
        self.augment = augment
        
        self.label_base_folder = label_base_folder

    def __len__(self):
        return len(self.label_keys)

    def __getitem__(self, idx):
        
        key = self.label_keys[idx]
        exp, trial, arena, center_frame_index = key
        img_folder_path = self.keypoint_labels[key]['image_folder']

        # select a range of labels around the center frame for output
        halfw = self.nframes_output // 2
        output_labels_list = []
        output_weights = []
        for j in range(-halfw, halfw+1):
            coords = np.full((14,2), np.nan)
            w = 0
            i = idx + j
            # Ensure that the surrounding labels are actually from adjacent frames.
            # If no adjacent labeled frame is available, the coords will be nans
            if i >= 0 and i < self.__len__():
                key_i = self.label_keys[i]
                if key_i[0:3] == key[0:3] and key_i[3] == center_frame_index + j:
                    coords = self.keypoint_labels[key_i]['coords']
                    w = 1
            output_labels_list += [coords]
            output_weights += [w]
        
        # Select a range of images around the center frame for input
        start_frame = center_frame_index - self.nframes_input // 2
        end_frame = center_frame_index + self.nframes_input // 2
        
        img_names = ['img' + str(f) + '.png' for f in range(start_frame, end_frame + 1)]
        full_img_paths = [os.path.join(img_folder_path, name) for name in img_names]

        input_image_list = [cv.imread(path, cv.IMREAD_GRAYSCALE) for path in full_img_paths]
        h, w = input_image_list[0].shape
        
        zoom = 1
        warp_matrix = np.eye(2,3)
        if self.augment:
          # Sample a random affine augmentation (also transforms the labels)
          if np.random.uniform() < 0.75:
              warp_matrix, output_labels_list, zoom = sample_affine_augmentation(
                (h,w), output_labels_list
              )
              # choose a random interpolation method
              interp = cv.INTER_NEAREST if np.random.uniform() < 0.25 else cv.INTER_LINEAR
              input_image_list = [
                cv.warpAffine(img, warp_matrix, (w,h), flags=interp) for img in input_image_list
              ]
          # With 1/4 probability, reverse the order of frames
          if np.random.uniform() < 0.25:
              input_image_list = input_image_list[::-1]
              output_labels_list = output_labels_list[::-1]
        
        
        center, radius = get_arena_circle(self.landmark_labels[key[0:3]])
            

        final_img_size = self.final_img_size
        
        if self.crop_type == 'localizer':
             # The of the arena will determine the center of the crop,
            center, radius = get_arena_circle(self.landmark_labels[key[0:3]])
            center_xy = warp_matrix @ np.concatenate([center, np.ones((1,))])
                
            crop_size = int(radius * 2 * 1.15)
            size_ratio = final_img_size / crop_size
    
            # cropped_input_images = []
            # for img in input_image_list:
            #     image_crop, xy_shift = extract_padded_crop(img, center_xy, crop_size)
            #     cropped_input_images += [cv.resize(image_crop, (final_img_size, final_img_size))]
        
        if self.crop_type == 'keypoint':
            
            crop_size = int(radius * 1.1)
            size_ratio = final_img_size / crop_size
            
            # The midpoint of the mouse will determine the center of the crop,
            # but with a small random offset for augmentation
            middle_frame = len(output_labels_list) // 2
            (xmin, ymin), (xmax, ymax) = nanrange(output_labels_list[middle_frame], axis=0)
            center_xy = np.array([(xmax+xmin)/2, (ymax+ymin)/2])
            
            if self.augment:
                random_offset = np.random.normal(0, crop_size / 20, 2)
                center_xy += random_offset
    
            # cropped_input_images = []
            # for img in input_image_list:
            #     image_crop, xy_shift = extract_padded_crop(img, center_xy, crop_size)
            #     cropped_input_images += [cv.resize(image_crop, (final_img_size, final_img_size))]
            
            # Shift and scale the labels to match the crop
            # for i in range(len(output_labels_list)):
            #     xy = output_labels_list[i]
            #     xy = (xy - xy_shift) * size_ratio
            #     
            #     outside_x = (xy[:,0] < 0) | (xy[:,0] > final_img_size)
            #     outside_y = (xy[:,1] < 0) | (xy[:,1] > final_img_size)
            #     outside = outside_x | outside_y
            #     
            #     xy[outside] = np.nan
            #     output_labels_list[i] = xy
                

        cropped_input_images = []
        for img in input_image_list:
            image_crop, xy_shift = extract_padded_crop(img, center_xy, crop_size)
            cropped_input_images += [cv.resize(image_crop, (final_img_size, final_img_size))]
            
        for i in range(len(output_labels_list)):
            xy = output_labels_list[i]
            xy = (xy - xy_shift) * size_ratio
            
            outside_x = (xy[:,0] < 0) | (xy[:,0] > final_img_size)
            outside_y = (xy[:,1] < 0) | (xy[:,1] > final_img_size)
            outside = outside_x | outside_y
            
            xy[outside] = np.nan
            output_labels_list[i] = xy
        
        
        
        sigma = 2 * size_ratio * zoom
        # Get the 14 target maps for the each input frame
        # target_maps_list = [
        #   labels_to_14_channels(final_img_size, final_img_size, xy, sigma=sigma)
        #   for xy in output_labels_list
        # ]
        # Convert the coordinate labels into heatmaps for the network output
        target_maps_list = []
        for xy in output_labels_list:
            maps = labels_to_14_channels(final_img_size, final_img_size, xy, sigma=sigma)
            # In localizer mode, take the max of all maps to form one map
            if self.crop_type == 'localizer':
                maps = np.max(maps, axis=0, keepdims=True)
            target_maps_list += [maps]
        
        x = np.array(cropped_input_images) / 255
        if self.augment:
            max_gain = 1.5 if np.quantile(x, 0.5) < 0.95 else 1.1 # some videos are already quite overexposed
            gain = np.random.uniform(.75, max_gain)
            gamma = np.random.uniform(.5, 1.5)
            x = x ** gamma
            x = x * gain
            x = np.clip(x, 0, 1)
        
        input_tensor = torch.tensor(x, dtype=torch.float32)
        output_tensor = torch.tensor(np.stack(target_maps_list, axis=1), dtype=torch.float32)
        true_coords = torch.tensor(np.array(output_labels_list), dtype=torch.float32)
        output_weights = torch.tensor(output_weights, dtype=torch.float32)
        
        # Dont include a redundant time dimension if there is only one frame
        if self.nframes_input == 1 and self.nframes_output == 1:
            input_tensor = input_tensor[0]
            output_tensor = output_tensor[:,0]
            true_coords = true_coords[0]
            
            return input_tensor[None], output_tensor, true_coords
        
        return input_tensor[None], output_tensor, true_coords, output_weights
        
        
        # y_pred = torch.tensor(target_maps_list[1][None])
        # xy, conf = coords_from_maps_topk(y_pred)
        # xy = num(xy[0,:,0])
        # 
        # plt.clf()
        # im = np.max(target_maps_list[1], axis=0)
        # plt.imshow(im, cmap='gray')
        # plot_mouse_lines(output_labels_list[1], linecol='blue', lw=0.3)
        # plot_mouse_lines(xy, linecol='red', lw=0.3)
        # plt.show()

        
          
        # middle_frame = len(input_image_list) // 2
        # plt.clf()
        # # plt.imshow(input_image_list[middle_frame], cmap='gray')
        # # plot_mouse_lines(output_labels_list[1], linecol='red', lw=0.3)
        # plt.imshow(cropped_input_images[middle_frame], cmap='gray')
        # plot_mouse_lines(output_labels_list[1], linecol='red', lw=0.3)
        # plt.show()
    
    def make_batch(self, batch_size, indices=None):
        
        if indices is None:
            indices = np.random.choice(self.__len__(), size=batch_size)
        
        
        input_images = []
        output_images = []
        true_coords = []
        weights = []
        
        single_frame = self.nframes_input == 1 and self.nframes_output == 1
        
        for b in range(batch_size):
            
            if single_frame:
                x, y, c = self.__getitem__(indices[b])
                input_images += [x]
                output_images += [y]
                true_coords += [c]
                
            else:
                
                x, y, c, w = self.__getitem__(indices[b])
                input_images += [x]
                output_images += [y]
                true_coords += [c]
                weights += [w]
            
            
        
        input_images = torch.stack(input_images)
        output_images = torch.stack(output_images)
        true_coords = torch.stack(true_coords)
        
        if single_frame:
            return input_images, output_images, true_coords
        
        weights = torch.stack(weights)
        
        return input_images, output_images, true_coords, weights





def make_frame_chunks(keys):
    """
    Given iterable of 4-tuple keys:
      (experiment, trial, arena, frame)
    return a list of chunks, where each chunk is a list of keys that:
      - share (experiment, trial, arena)
      - have consecutive frame numbers.
    """
    groups = defaultdict(list)
    
    # Group by (experiment, trial, arena)
    for key in keys:
        groups[key[:3]].append(key)
    
    chunks = []
    for group_keys in groups.values():
        # Sort within each (experiment, trial, arena) by frame
        group_keys.sort(key=lambda k: k[3])
        if not group_keys:
            continue
        
        current_chunk = [group_keys[0]]
        for prev, cur in zip(group_keys, group_keys[1:]):
            # If frame is consecutive, stay in the same chunk
            if cur[3] == prev[3] + 1:
                current_chunk.append(cur)
            else:
                # Break the chunk
                chunks.append(current_chunk)
                current_chunk = [cur]
        chunks.append(current_chunk)
    
    return chunks

def split_dict_by_chunks(keys, proportions, seed=0):
    """
    Split a dict with 4-tuple keys (exp, trial, arena, frame) into
    len(proportions) parts, keeping consecutive-frame chunks together.

    Parameters
    ----------
    keys: list of tuples
        like (experiment, trial, arena, frame)
    proportions : sequence of floats
        e.g. (0.7, 0.1, 0.2) or (0.9, 0.1).
        Should sum to ~1.0.
    seed : int
        RNG seed for shuffling chunks.

    Returns
    -------
    parts : list of dict
        List of dictionaries [part0, part1, ..., part_{k-1}],
        where k = len(proportions).
    """
    proportions = np.array(proportions)
    if len(proportions) == 0:
        raise ValueError("proportions must be a non-empty sequence")

    total_prop = sum(proportions)
    if total_prop == 0:
        raise ValueError('needs non zero proportions')
    proportions = proportions / total_prop

    chunks = make_frame_chunks(keys)

    # Shuffle chunks for randomness
    rng = random.Random(seed)
    rng.shuffle(chunks)

    # Total number of frames
    total_frames = sum(len(chunk) for chunk in chunks)

    # Cumulative frame thresholds for each part (except the last)
    cum_props = []
    s = 0.0
    for p in proportions:
        s += p
        cum_props.append(s)
    # Convert to frame counts
    thresholds = [int(round(cp * total_frames)) for cp in cum_props]

    # Prepare containers: one list of keys per part
    n_parts = len(proportions)
    part_keys = [[] for _ in range(n_parts)]

    count = 0   # frames already assigned
    for chunk in chunks:
        # Decide which part this chunk goes to based on current count
        # We assign to the smallest i such that count < thresholds[i]
        # (for the last part, the condition always holds by construction)
        for i in range(n_parts):
            if count < thresholds[i]:
                target_idx = i
                break
        else:
            # Fallback: if for some reason we didn't break, assign to last part
            target_idx = n_parts - 1

        part_keys[target_idx].extend(chunk)
        count += len(chunk)

    return part_keys

def partition_dataset(dataset, proportions, augment, seed=0):
    
    if len(augment) != len(proportions):
        raise ValueError('augmentation list should be same length as proportions')
    
    partition_keys = split_dict_by_chunks(dataset.label_keys, proportions, seed)
    
    datasets = []
    for p, part_keys in enumerate(partition_keys):
        
        part = MouseMultiFrameDataset(
          label_base_folder = dataset.label_base_folder,
          final_img_size=dataset.final_img_size,
          nframes_input=dataset.nframes_input,
          nframes_output=dataset.nframes_output,
          crop_type=dataset.crop_type,
          augment = augment[p]
        )
        part.label_keys = part_keys
        datasets += [part]
    
    return datasets

# label_base_folder = 'C:/Users/NeuroAdmin/Desktop/Gregglab/mouse_tracking/torch/june_vision/new_labeled_dataset/'
# data = MouseMultiFrameDataset(
#   label_base_folder,
#   final_img_size=144,
#   nframes_input=1,
#   nframes_output=1,
#   crop_type='keypoint'
# )
# 
# idx = np.random.choice(len(data))
# input_img, output_img, true_coords = data.__getitem__(idx)
# 
# 
# img = num(input_img[0])
# coords = num(true_coords)
# plt.clf()
# plt.imshow(img, cmap='gray')
# plot_mouse_lines(coords, linecol='red', lw=2)
# plt.show()
