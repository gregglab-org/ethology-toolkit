# localizer_dataset.py -- training dataset for the localizer model (stage 1: find the animal).
#
# Adapted from ../../original_code/localizer/localizer_dataset.py (the code used for the paper) so it no longer depends on our folder layout, file formats
# or 14-point skeleton:
#   - __init__ takes labels already read from disk (data_source.read_labels) instead of
#     walking folders itself;
#   - images are read with a function passed in (data_source.load_frames);
#   - crop position/size and network input size come from a function passed in
#     (crop_settings.py); the localizer's crop and input may be non-square;
#   - the number of keypoints and the left/right pairs come from skeleton.py;
#   - the video part of a label key is key[:-1] and the frame is key[-1], so keys
#     need not be (experiment, trial, arena, frame).
# Everything else (augmentation, cropping, target maps) is unchanged.
# See ../README.md before adapting.

import torch
import cv2 as cv
import numpy as np
import pandas as pd
import os
import re
from torch.utils.data import Dataset, DataLoader
# (The original imported label readers from utils here; they are now used only in data_source.py.)

class MouseMultiframeLocalizerDataset(Dataset):
    def __init__(self, keypoint_labels, landmark_labels, load_frames, get_crop,
                 n_keypoints, left_right_pairs,
                 nframes_input=3, nframes_output=1, augment=True):
        """
        Training data for the localizer: a crop of the frame (ours: the arena) resized to a
        small standard input, with one target map marking all keypoints, so the network
        learns where the animal is. Crop and input size come from get_crop.

        Args (labels and load_frames from data_source.py, get_crop from crop_settings.py,
        the next two from skeleton.py):
            keypoint_labels (dict): labelled frames, from data_source.read_labels()
            landmark_labels (dict): per-video landmarks, from data_source.read_labels()
            load_frames (function): data_source.load_frames
            get_crop (function): crop_settings.localizer_crop
            n_keypoints (int): skeleton.N_KEYPOINTS
            left_right_pairs (list of (int, int)): skeleton.LEFT_RIGHT_PAIRS
            nframes_input (int): number of video frames fed to the network (odd),
                centred on the labelled frame
            nframes_output (int): number of frames with target maps (odd)
            augment (bool): random augmentation (training) or none (validation)

        Adapted from the lab's original class, whose __init__ walked our label folders
        itself. That code now lives in data_source.read_labels(). After construction this
        object has the same attributes, with the same values, as the original
        (keypoint_labels, landmark_labels, label_keys, nframes_input, nframes_output,
        augment), plus four new ones holding the data-specific functions and the skeleton.
        """
        
        # Labels, already read from disk by data_source.read_labels()
        self.keypoint_labels = keypoint_labels
        self.landmark_labels = landmark_labels
        self.label_keys = list(keypoint_labels.keys())
        self.nframes_input = nframes_input
        self.nframes_output = nframes_output
        self.augment = augment
        
        # Data-specific functions (data_source.py, crop_settings.py) and skeleton (skeleton.py)
        self.load_frames = load_frames
        self.get_crop = get_crop
        self.n_keypoints = n_keypoints
        self.left_right_pairs = left_right_pairs

    def __len__(self):
        return len(self.keypoint_labels)

    def __getitem__(self, idx):
        
        key = self.label_keys[idx]
        center_frame_index = key[-1]  # last element of the key is the frame number
        img_folder_path = self.keypoint_labels[key]['image_folder']

        # select a range of labels around the center frame for output
        halfw = self.nframes_output // 2
        output_labels_list = []
        output_weights = []
        for j in range(-halfw, halfw+1):
            coords = np.full((self.n_keypoints,2), np.nan)
            w = 0
            i = idx + j
            # Ensure that the surrounding labels are actually from adjacent frames.
            # If no adjacent labeled frame is available, the coords will be nans
            if i >= 0 and i < self.__len__():
                key_i = self.label_keys[i]
                if key_i[:-1] == key[:-1] and key_i[-1] == center_frame_index + j:
                    coords = self.keypoint_labels[key_i]['coords']
                    w = 1
            output_labels_list += [coords]
            output_weights += [w]
        
        # Select a range of images around the center frame for input
        start_frame = center_frame_index - self.nframes_input // 2
        end_frame = center_frame_index + self.nframes_input // 2
        
        # How frames are found and read is defined in data_source.load_frames
        input_image_list = self.load_frames(img_folder_path, list(range(start_frame, end_frame + 1)))
        h, w = input_image_list[0].shape
        
        zoom = 1
        warp_matrix = np.array(
          [
            [1,0,0],
            [0,1,0]
          ]
        )
        if self.augment:
          # Sample a random affine augmentation (also transforms the labels)
          if np.random.uniform() < 0.75:
              warp_matrix, output_labels_list, zoom = self.sample_affine_augmentation(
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
        
        # landmarks = self.landmark_labels[key[0:3]]
        # for p in ['circle1', 'circle2', 'circle3']:
        #     xy = landmarks[p].to_numpy()
        #     xy1 = np.concatenate([xy, np.ones((1,))])
        #     warp_matrix @ xy1
        
        # Crop centre and size (video pixels) and network input size are defined in
        # crop_settings.localizer_crop (ours: a square of 2.3 arena radii around the arena
        # centre, resized to 128 x 128). crop_size and final_img_size are (width, height).
        center, crop_size, final_img_size = self.get_crop((h, w), self.landmark_labels.get(key[:-1]))
        # The crop centre moves with the augmentation warp
        center_xy = warp_matrix @ np.concatenate([center, np.ones((1,))])
        final_w, final_h = final_img_size
        # Scale from video pixels to network pixels, for x and y
        size_ratio = np.array([final_w / crop_size[0], final_h / crop_size[1]])

        cropped_input_images = []
        for img in input_image_list:
            image_crop, xy_shift = self.extract_padded_crop(img, center_xy, crop_size)
            cropped_input_images += [cv.resize(image_crop, (final_w, final_h))]
        
        
        # Shift and scale the labels to match the crop
        output_labels_list = [(xy - xy_shift) * size_ratio for xy in output_labels_list]
        
        sigma = 2 * size_ratio.mean() * zoom
        # Get the 14 target maps for the each input frame
        target_maps_list = []
        for xy in output_labels_list:
            maps = self.labels_to_14_channels(final_h, final_w, xy, sigma=sigma)
            allpoints = np.max(maps, axis=0, keepdims=True)
            target_maps_list += [allpoints]
        
        
        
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
        
        return input_tensor[None], output_tensor, true_coords, output_weights
        
        
        # y_pred = torch.tensor(target_maps_list[0][None])
        # xy, conf = coords_from_maps_topk(y_pred, wsize=3, k_guesses = 14)
        # xy = num(xy[0,0,:])
        # 
        # plt.clf()
        # im = np.max(target_maps_list[0], axis=0)
        # #plt.imshow(im, cmap='gray')
        # plt.imshow(cropped_input_images[0], cmap='gray')
        # plot_mouse_lines(output_labels_list[0], linecol='blue', lw=0.3)
        # plot_mouse_lines(xy, linecol='red', lw=0.3)
        # plt.show()

        
          
        # middle_frame = len(input_image_list) // 2
        # plt.clf()
        # # plt.imshow(input_image_list[middle_frame], cmap='gray')
        # # plot_mouse_lines(output_labels_list[1], linecol='red', lw=0.3)
        # plt.imshow(cropped_input_images[middle_frame], cmap='gray')
        # plot_mouse_lines(output_labels_list[1], linecol='red', lw=0.3)
        # plt.show()
        
    def sample_affine_augmentation(self, shape, xy_list, rotation_range=(0,360), zoom_range=(.95, 1.05)):

        h, w = shape
        middle_frame = len(xy_list) // 2

        # Translation matrices for doing rotation around the center
        trans_for = np.diag([1,1,1])
        trans_back = np.diag([1,1,1])
        trans_for[0:2,2] = [w/2, h/2]
        trans_back[0:2,2] = [-w/2, -h/2]

        # Homogeneous coordinates (concatenating 1 in the z place)
        xy_orig = [np.stack([xy[:,0], xy[:,1], np.repeat(1,self.n_keypoints)]) for xy in xy_list]
        
        points_present, = np.where(~np.isnan(xy_list[middle_frame][:,0]))
        
        def flip_handedness(xy_orig):
            xy = xy_orig.copy()
            # Swap each left/right pair (skeleton.LEFT_RIGHT_PAIRS; for us the ears,
            # body sides and hips)
            for left, right in self.left_right_pairs:
                xy[:,left] = xy_orig[:,right]
                xy[:,right] = xy_orig[:,left]
            
            return xy

        # Sample affine warps until we get one that keeps all points (of the middle frame) 
        # within the image (most will)
        while True:

            xy_list = xy_orig.copy()

            degrees = np.random.uniform(low = rotation_range[0], high = rotation_range[1])
            theta = degrees / 180 * np.pi
            zoom = np.random.uniform(low = zoom_range[0], high = zoom_range[1])

            rot_matrix = np.array([[np.cos(theta), -np.sin(theta), 0],
                                   [np.sin(theta), np.cos(theta), 0],
                                   [0,0,1]])

            flip_matrix = np.diag([-1,1,1])
            flip_matrix[0,2] = w

            zoom_matrix = np.diag([zoom, zoom, 1])

            # Build the warp matrix by composing rotation, zoom, and translation
            warp_matrix = trans_for @ zoom_matrix @ rot_matrix @ trans_back

            flip = np.random.uniform() > 0.5
            if flip:
                # Adjust handedness
                xy_list = [flip_handedness(xy) for xy in xy_list]
                warp_matrix = warp_matrix @ flip_matrix

            
            xy_list = [warp_matrix @ xy for xy in xy_list]

            # Check if all points are still in the image
            xy = xy_list[middle_frame]
            padw = 7
            xinside = (xy[0,:] > padw) & (xy[0,:] < w - padw)
            yinside = (xy[1,:] > padw) & (xy[1,:] < h - padw)
            inside, = np.where(xinside & yinside)

            if len(inside) == len(points_present):
              if np.all(np.equal(inside, points_present)):
                break
        
        xy_list = [np.stack([xy[0], xy[1]], axis=1) for xy in xy_list]
        
        return warp_matrix[0:2, :], xy_list, zoom
    
    def labels_to_14_channels(self, h, w, xy, sigma=3):
        # (Name kept from the original; makes one map per keypoint, self.n_keypoints in all.)
  
        label_map = np.zeros(shape = (self.n_keypoints, h, w))
        if xy is None:
            return label_map
        
        sig_pix = int(np.ceil(sigma*2))
        sigmasqr = sigma**2
        
        for p in range(self.n_keypoints):
            
            x = xy[p,0]
            y = xy[p,1]
            if np.isnan(x):
              continue

            row = int(np.round(y, decimals=0))
            col = int(np.round(x, decimals=0))
            
            # Loop over a square around the pixel to render the Gaussian bump
            for j in range(-sig_pix, sig_pix+1):
        
                pixy = row + j
                if pixy >= h or pixy < 0:
                  continue
                
                for i in range(-sig_pix, sig_pix+1):
                  
                    pixx = col + i
                    if pixx >= w or pixx < 0:
                      continue
                    
                    # Measure distance from the center of the pixel to the label point
                    distsqr = (x - (pixx - 0.5))**2 + (y - (pixy - 0.5))**2
                    bump_val = np.exp(- distsqr / sigmasqr / 2)
                    label_map[p, pixy, pixx] = bump_val
      
    
        return label_map
    
    def extract_padded_crop(self, image, center_xy, crop_width):
        # crop_width: one number for a square crop, or (width, height).
        # Parts of the crop outside the image are filled with zeros.
        if np.ndim(crop_width) == 0:
            crop_w, crop_h = crop_width, crop_width
        else:
            crop_w, crop_h = crop_width
        
        height_orig, width_orig = image.shape
        image_crop = np.zeros((crop_h, crop_w))
        xstart = int(center_xy[0] - crop_w / 2)
        ystart = int(center_xy[1] - crop_h / 2)
        xend = xstart + crop_w
        yend = ystart + crop_h
        
        xy_shift = (xstart, ystart)
        
        target_xstart = -min(xstart, 0)
        target_xend = crop_w - max(xend - width_orig, 0)
        target_ystart = -min(ystart, 0)
        target_yend = crop_h - max(yend - height_orig, 0)
        
        xstart, ystart = max(xstart, 0), max(ystart, 0)
        xend, yend = min(xend, width_orig), min(yend, height_orig)
        
        image_crop[target_ystart:target_yend, target_xstart:target_xend] = image[ystart:yend, xstart:xend]
        
        return image_crop, xy_shift
    
    def make_random_batch(self, batch_size):
        
        indices = np.random.choice(self.__len__(), size=batch_size)
        for i in indices:
            print(self.label_keys[i])
        
        input_images = []
        output_images = []
        true_coords = []
        weights = []
        
        for b in range(batch_size):
            
            x, y, c, w = self.__getitem__(indices[b])
            
            input_images += [x]
            output_images += [y]
            true_coords += [c]
            weights += [w]
            
            
        
        input_images = torch.stack(input_images)
        output_images = torch.stack(output_images)
        true_coords = torch.stack(true_coords)
        weights = torch.stack(weights)
        
        return input_images, output_images, true_coords, weights

# --- Example: build the dataset in two stages (run these lines by hand) ---
# import sys; sys.path.append('..')   # the code/ folder, for data_source, skeleton, utils
# import data_source, crop_settings, skeleton
# label_base_folder = 'path/to/labeled_dataset'
# keypoint_labels, landmark_labels = data_source.read_labels(label_base_folder)
# data = MouseMultiframeLocalizerDataset(
#   keypoint_labels, landmark_labels,
#   data_source.load_frames, crop_settings.localizer_crop,
#   skeleton.N_KEYPOINTS, skeleton.LEFT_RIGHT_PAIRS
# )
# 
# x, y, c, w = data.make_random_batch(1)


# 
# i=-1
# 
# i+=1
# im = num(x[0,0,i])
# plt.clf()
# plt.imshow(im, cmap='gray')
# plt.text(64, 12, str(i - 1))
# yi = i - 1
# if yi >= 0 and yi < 1:
#   coords, conf = coords_from_maps_topk(y[:,:,yi], wsize=3, k_guesses=14)
#   coords = num(coords[0,0])
#   plot_mouse_lines(num(c[0,yi]), linecol='blue', lw=0.3)
#   plot_mouse_lines(coords, linecol='red', lw=0.3)
# plt.show()
