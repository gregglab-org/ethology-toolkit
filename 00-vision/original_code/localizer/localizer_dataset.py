import torch
import cv2 as cv
import numpy as np
import pandas as pd
import os
import re
from torch.utils.data import Dataset, DataLoader
from utils import read_DLC_label_csv, read_label_csv, get_arena_circle, nanrange, trial_arena_from_name

class MouseMultiframeLocalizerDataset(Dataset):
    def __init__(self, label_base_folder, nframes_input=3, nframes_output=1, augment=True):
        """
        Args:
            data_dir (str): .
            
        """
        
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
        self.nframes_input = nframes_input
        self.nframes_output = nframes_output
        self.augment = augment

    def __len__(self):
        return len(self.keypoint_labels)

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
        
        # The of the arena will determine the center of the crop,
        center, radius = get_arena_circle(self.landmark_labels[key[0:3]])
        center_xy = warp_matrix @ np.concatenate([center, np.ones((1,))])
            
        crop_size = int(radius * 2 * 1.15)
        final_img_size = 128
        size_ratio = final_img_size / crop_size

        cropped_input_images = []
        for img in input_image_list:
            image_crop, xy_shift = self.extract_padded_crop(img, center_xy, crop_size)
            cropped_input_images += [cv.resize(image_crop, (final_img_size, final_img_size))]
        
        
        # Shift and scale the labels to match the crop
        output_labels_list = [(xy - xy_shift) * size_ratio for xy in output_labels_list]
        
        sigma = 2 * size_ratio * zoom
        # Get the 14 target maps for the each input frame
        target_maps_list = []
        for xy in output_labels_list:
            maps = self.labels_to_14_channels(final_img_size, final_img_size, xy, sigma=sigma)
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
        xy_orig = [np.stack([xy[:,0], xy[:,1], np.repeat(1,14)]) for xy in xy_list]
        
        points_present, = np.where(~np.isnan(xy_list[middle_frame][:,0]))
        
        def flip_handedness(xy_orig):
            xy = xy_orig.copy()
            # Swap left and right ear
            xy[:,2] = xy_orig[:,3]
            xy[:,3] = xy_orig[:,2]
            # Swap body left and body right
            xy[:,5] = xy_orig[:,7]
            xy[:,7] = xy_orig[:,5]
            # Swap left and right hip
            xy[:,8] = xy_orig[:,10]
            xy[:,10] = xy_orig[:,8]
            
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
  
        label_map = np.zeros(shape = (14, h, w))
        if xy is None:
            return label_map
        
        sig_pix = int(np.ceil(sigma*2))
        sigmasqr = sigma**2
        
        for p in range(14):
            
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

# data = MouseMultiframeLocalizerDataset(
#   label_base_folder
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
