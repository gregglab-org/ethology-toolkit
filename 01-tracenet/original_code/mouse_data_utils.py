import matplotlib.pyplot as plt
import numpy as np
import torch
import pandas as pd
import re
import pickle as pkl
import os

def load(path):
    with open(path, 'rb') as f:
        x = pkl.load(f)
    return x

def save(x, path):
    with open(path, 'wb') as f:
        pkl.dump(x, f)

def draw_mouse(im, coords):
    """
    Draws points and lines on the mouse image.
    
    Args:
        im: The image (as a NumPy array) to draw on.
        coords: A NumPy array of shape (14, 2) containing the coordinates of the points.
    """
    # Define the color palette and line colors
    pal = [(int(c[2] * 255), int(c[1] * 255), int(c[0] * 255)) for c in np.linspace([1, 0, 0], [0, 1, 1], 14)]  # Rainbow colors
    size = 1
    linecol = (255, 102, 102)  # RGB (0.4, 0.4, 1) converted to BGR
    green = (0, 255, 0)
    
    # If the image is black and white
    if len(im.shape) < 3:
      pal = [255] * 14
      linecol = 255
      green = 255

    # Helper function to check if coordinates are valid
    def valid_coord(point):
        return not np.isnan(point[0]) and not np.isnan(point[1])

    # Draw lines for different body parts
    def draw_lines(indices, color):
        for p in range(1, len(indices)):
            if valid_coord(coords[indices[p - 1]]) and valid_coord(coords[indices[p]]):
                pt1 = tuple(map(int, coords[indices[p - 1]]))
                pt2 = tuple(map(int, coords[indices[p]]))
                cv.line(im, pt1, pt2, color, thickness=1)

    # Center line
    spine = [0, 1, 4, 6, 9, 11, 12, 13]
    draw_lines(spine, linecol)

    # Left line
    left = [0, 2, 5, 8, 11]
    draw_lines(left, green)  # Green

    # Right line
    right = [0, 3, 7, 10, 11]
    draw_lines(right, linecol)

    # Middle line
    middle = list(range(5, 8))
    draw_lines(middle, linecol)

    # Hip line
    hip = list(range(8, 11))
    draw_lines(hip, linecol)

    # Diamond line
    diamond = [1, 2, 4, 3, 1]
    draw_lines(diamond, linecol)

    # Draw points
    for p in range(14):
        if valid_coord(coords[p]):
            center = tuple(map(int, coords[p]))
            color = pal[p]
            cv.circle(im, center, size, color, thickness=-1)

    return im

def plot_mouse_lines(coords, linecol='white', lw=1, dotsize=2, mask=None):
    
    if mask is None:
        mask = np.full((len(coords),), np.True_)

    # Draw lines for different body parts
    def draw_lines(indices, color):
        x = coords[indices,0]
        y = coords[indices,1]
        submask = mask[indices]
        for i in range(len(x)-1):
            style = ':' if ~submask[i] or ~submask[i+1] else '-'
            _=plt.plot(x[i:(i+2)], y[i:(i+2)], color = color, lw=lw, linestyle=style)
        #plt.plot(x,y, color=color,lw=lw)
        
    # Center line
    spine = [0, 1, 4, 6, 9, 11, 12, 13]
    draw_lines(spine, linecol)

    # Left line
    left = [0, 2, 5, 8, 11]
    draw_lines(left, linecol)  # Green

    # Right line
    right = [0, 3, 7, 10, 11]
    draw_lines(right, linecol)

    # Middle line
    middle = list(range(5, 8))
    draw_lines(middle, linecol)

    # Hip line
    hip = list(range(8, 11))
    draw_lines(hip, linecol)

    # Diamond line
    diamond = [1, 2, 4, 3, 1]
    draw_lines(diamond, linecol)

    # Draw points
    _=plt.scatter(coords[mask,0], coords[mask,1], color=linecol, s=dotsize)
    _=plt.scatter(coords[~mask,0], coords[~mask,1], facecolors='none', edgecolors=linecol, linewidth=0.5)

def num(x):
    if type(x) is np.ndarray:
        return x
    return x.detach().cpu().numpy() 

def find_nan_gaps(x):
    """
    Find the starting and stopping indices of contiguous NaN gaps in the array x.
    """
    is_na = np.isnan(x)
    df = np.diff(is_na.astype(int))
    
    nastart = np.where(df == 1)[0] + 1
    nastop = np.where(df == -1)[0]

    # Deal with endpoint issues
    if len(nastop) == 0 and len(nastart) > 0:
        nastop = np.array([len(x) - 1])
    
    missing_first_start = len(nastop) > 0
    if len(nastart) > 0:
        if nastart[0] <= nastop[0]:
            missing_first_start = False
    if missing_first_start:
        nastart = np.insert(nastart, 0, 0)
    if len(nastart) > len(nastop):
        nastop = np.append(nastop, len(x) - 1)

    return nastart, nastop

def lerp(x, index1, index2):
    """
    Perform linear interpolation for the gap between index1 and index2 in the array x.
    """
    xbefore = x[index1 - 1] if index1 > 0 else np.nan
    xafter = x[index2 + 1] if index2 + 1 < len(x) else np.nan

    gap = index2 - index1 + 1
    t = np.arange(1, gap + 1) / (gap + 1)

    if np.isnan(xbefore):
        xbefore = xafter
    if np.isnan(xafter):
        xafter = xbefore
    if np.isnan(xbefore) and np.isnan(xafter):
        return np.full(gap, np.nan)

    xlerp = xbefore + t * (xafter - xbefore)
    return xlerp

def fill_nan_gaps(x, max_len=np.inf):
    
    x = x.copy()
    starts, stops = find_nan_gaps(x)
    for i in range(len(starts)):
        
        rng = range(starts[i], stops[i]+1)
        if len(rng) < max_len:
            x[rng] = lerp(x, starts[i], stops[i])
    
    return x

def blur(x, window):
    
    halfw = window // 2
    k = np.arange(-halfw, halfw + 1)
    sigma = halfw / 2
    k = np.exp(-.5 * (k / sigma) ** 2)
    k /= k.sum()  # Normalize the kernel
    
    pad_left = np.full(halfw, np.mean(x[:100]))
    pad_right = np.full(halfw, np.mean(x[-100:]))
    x = np.concatenate([pad_left, x, pad_right])
    
    return np.convolve(x, k, 'valid')

def plot(x):
    
    if type(x) is torch.Tensor:
        x = num(x)
    
    plt.clf()
    plt.plot(range(len(x)), x)
    plt.show()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def hist(x, breaks=25):
    
    if type(x) is torch.Tensor:
        x = num(x)
    
    plt.clf()
    plt.hist(x.flatten(), bins=breaks)
    plt.show()

def nanrange(x, axis=None):
    if axis is None:
        axis = tuple(range(len(x.shape)))
    return np.nanmin(x, axis=axis), np.nanmax(x,axis=axis)

def where_max(x):
    
    if type(x) is torch.Tensor:
      x = num(x)
    return np.where(x == np.nanmax(x))



def read_label_csv(file):
  
    labels = pd.read_csv(file, header=[0,1])
    image_names = labels.iloc[:,0].to_list()
            
    # Second row in labels says if a column 'x' vs 'y'
    xcolumns = np.array([coord == 'x' for part, coord in labels.columns])
    ycolumns = np.array([coord == 'y' for part, coord in labels.columns])
    
    xcoords = labels.iloc[:, xcolumns].to_numpy()
    ycoords = labels.iloc[:, ycolumns].to_numpy()
    xy = np.stack([xcoords, ycoords], axis=2)
  
    part_names = [part for part, coord in labels.iloc[1:, xcolumns].columns]
    
    return xy, image_names, part_names

def read_DLC_label_csv(file):
    
    labels = pd.read_csv(file)
            
    # Second row in DLC labels says if a column 'x' vs 'y'
    xcolumns = (labels.iloc[1,] == 'x').to_numpy()
    ycolumns = (labels.iloc[1,] == 'y').to_numpy()
    
    # The first fow contains part names (duplicated for x and y)
    part_names = labels.iloc[0, xcolumns].to_list()
    
    xcoords = labels.iloc[2:, xcolumns].apply(pd.to_numeric, errors='coerce')
    ycoords = labels.iloc[2:, ycolumns].apply(pd.to_numeric, errors='coerce')
    xcoords.columns = part_names
    ycoords.columns = part_names
    
    image_names = labels.iloc[2:,2].to_list()
    
    return xcoords, ycoords, image_names

def trial_arena_from_name(string):
    match = re.search(r"trial\s*(\d+)\s*arena\s*(\d+)", string, re.IGNORECASE)
    if match:
        trial = int(match.group(1))
        arena = int(match.group(2))
        return (trial, arena)
    else:
        return None

def get_arena_circle(xy):
    """
    xy is a dictionary with keys 'circle1', 'circle2', 'circle3'.
    This function returns the center and radius of the circle through the three points.
    """
    x1, y1 = xy['circle1']
    x2, y2 = xy['circle2']
    x3, y3 = xy['circle3']

    D = 2 * (x1*(y2 - y3) + x2*(y3 - y1) + x3*(y1 - y2))
    if D == 0:
        raise ValueError("Points are collinear or determinant is zero; no unique circle can be formed.")

    Ux = ((x1**2 + y1**2)*(y2 - y3) +
          (x2**2 + y2**2)*(y3 - y1) +
          (x3**2 + y3**2)*(y1 - y2)) / D

    Uy = ((x1**2 + y1**2)*(x3 - x2) +
          (x2**2 + y2**2)*(x1 - x3) +
          (x3**2 + y3**2)*(x2 - x1)) / D
          
    center = np.array([Ux, Uy])
    radius = np.sqrt(np.sum((center - xy['circle1'])**2))
    
    return center, radius

def get_tunnel_center(xy, assay):
    """
    xy is a dictionary with named x,y coordinates of arena landmarks.
    assay is a string, either '5xFAD' or 'metabolic'. Anything else will return None.
    
    The tunnel center is labeled with the name 'entrance_left' in metabolic state foraging trials.
    The same point is not explicitly labeled for 5xFAD trials,
    but can be infered from 'entrance_left' and 'entrance_right' with a bit of geometry.
    
    The reason for this is that the two assays have slightly different designs for the arena entrance.
    I labeled 5xFAD arenas first, with 'entrance_left' and 'entrance_right',
    then I labeled metabolic state trials with the same DLC project.
    
    This function handles both cases and returns a tunnel center point.
    The result is the same physical location for both arena types.
    
    Neuropixel arenas have no tunnel center.
     
    """
    
    if type(assay) is not str:
        return None
    
    if assay == '5xFAD':
        
        left = xy['entrance_left']
        right = xy['entrance_right']
        
        tunnel_diff = np.array(right - left)
        perp = np.array([-tunnel_diff[1], tunnel_diff[0]])
        tunnel_center = left + tunnel_diff / 2 + perp / 2
        
        return tunnel_center
    
    if assay == 'metabolic':
        return xy['entrance_left']
    
    return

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

def labels_to_14_channels(h, w, xy, sigma=3):
  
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

def sample_affine_augmentation(shape, xy_list, rotation_range=(0,360), zoom_range=(.95, 1.05)):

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

def single_frame_MSE(y, yhat, sample_weights=None):
    
    squares = (y - yhat)**2
    map_weight = y * 10 + 1
    errors = squares * map_weight
    batch_losses = torch.mean(errors, dim=(1,2,3))
    if sample_weights is not None:
        batch_losses = batch_losses * sample_weights
    loss = torch.mean(batch_losses)
    
    return loss


def multiframe_MSE(y, yhat, frame_weights):
    
    squares = (y - yhat)**2
    map_weight = y * 10 + 1
    frame_losses = torch.mean(squares * map_weight, dim=(1,3,4))
    loss = torch.mean(frame_losses * frame_weights)
    
    return loss

def coords_from_maps_topk(y_pred, wsize=15, k_guesses=3):
    """
    Computes sub-pixel predictions based on local weighted averages and top-k peaks.

    Args:
        y_pred: Tensor of predicted confidence maps, shape (batch_size, 14, 384, 512).
        wsize: Window size for local weighted average calculation.
        k_guesses: Number of top local peaks to consider.

    Returns:
        x_preds: Tensor of x-coordinates for top k guesses, shape (batch_size, 14, k_guesses).
        y_preds: Tensor of y-coordinates for top k guesses, shape (batch_size, 14, k_guesses).
        confs: Tensor of confidence values for top k guesses, shape (batch_size, 14, k_guesses).
    """

    batch_size, num_parts, height, width = y_pred.shape
    halfw = wsize // 2

    # Flatten the spatial dimensions for ease of top-k selection
    y_pred_flat = y_pred.view(batch_size, num_parts, -1)  # Shape: (batch_size, num_parts, height * width)

    # Find the top 200 values and their indices (oversampling for local peak filtering)
    top_vals, top_indices = torch.topk(y_pred_flat, k=200, dim=2)  # Shape: (batch_size, num_parts, 200)
    
    
    # Precompute neighbor offsets in flattened space
    neighbor_offsets = []
    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            if dx == 0 and dy == 0:
                continue
            neighbor_offsets.append(dy * width + dx)
    
    # Calculate neighbor indices
    neighbor_offsets = torch.tensor(neighbor_offsets).to(y_pred.device)  # Shape: (8,)
    neighbor_indices = top_indices[..., None] + neighbor_offsets  # Shape: (batch_size, num_parts, 200, 8)
    
    # Remember which indices are oob to set their values to zero
    neighbor_indices = neighbor_indices.view(batch_size, num_parts, -1)
    oob = torch.logical_or(neighbor_indices < 0, neighbor_indices >= y_pred_flat.shape[2]-1)
    
    # Gather neighbor values
    neighbor_indices = torch.clamp(neighbor_indices, min=0, max=y_pred_flat.shape[2]-1)
    neighbor_values = torch.gather(y_pred_flat, 2, neighbor_indices)
    neighbor_values[oob] = 0
    neighbor_values = neighbor_values.view(batch_size, num_parts, 200, 8)
    
    # Compare pixels to neighbors to determine if a pixel is a local max
    neighbor_maxes, _ = torch.max(neighbor_values, dim=3)
    is_local_max = top_vals >= neighbor_maxes  # Shape: (batch_size, num_parts, 200)
    
    # Mask valid local maxima and select top-k valid peaks
    valid_top_vals = torch.where(is_local_max, top_vals, torch.tensor(float('-inf'), device=y_pred.device))
    valid_top_vals, valid_indices = torch.topk(valid_top_vals, k=k_guesses, dim=2)  # Shape: (batch_size, num_parts, k_guesses)
    
    # Apply valid indices to retrieve final coordinates
    top_indices = torch.gather(top_indices, 2, valid_indices)
    top_cols = top_indices % width
    top_rows = top_indices // width

    # Clamp the coordinates to ensure valid window bounds
    top_cols = torch.clamp(top_cols, min=halfw, max=width - halfw - 1)
    top_rows = torch.clamp(top_rows, min=halfw, max=height - halfw - 1)
    
    top_cols_cpu = top_cols.cpu().numpy()
    top_rows_cpu = top_rows.cpu().numpy()

    # Create coordinate grids for window calculations
    xwindow = torch.arange(-halfw, halfw + 1, device=y_pred.device).float() - 0.5
    ywindow = torch.arange(-halfw, halfw + 1, device=y_pred.device).float() - 0.5
    x_square, y_square = torch.meshgrid(xwindow, ywindow, indexing='xy')

    # Expand grids to match the batch and part dimensions
    x_squares = x_square[None, None, :, :]
    y_squares = y_square[None, None, :, :]

    # Collect local windows for all peaks
    windows = torch.zeros((batch_size, num_parts, k_guesses, wsize, wsize), device=y_pred.device)
    for ex in range(batch_size):
        for p in range(num_parts):
            for k in range(k_guesses):
                x, y = top_cols_cpu[ex, p, k], top_rows_cpu[ex, p, k]
                x_start, x_end = x - halfw, x + halfw + 1
                y_start, y_end = y - halfw, y + halfw + 1
                windows[ex, p, k] = y_pred[ex, p, y_start:y_end, x_start:x_end]
    
    # Clamp and normalize all windows in one operation
    windows = torch.clamp(windows, min=0, max=1)
    window_sums = windows.sum(dim=(-2, -1), keepdim=True)  # Sum over the last two dimensions
    windows = windows / (window_sums + (window_sums == 0).float())  # Avoid division by zero

    # Compute weighted averages for all peaks
    x_preds = torch.sum(windows * (x_squares + top_cols[:, :, :, None, None]), dim=(-2, -1))
    y_preds = torch.sum(windows * (y_squares + top_rows[:, :, :, None, None]), dim=(-2, -1))
    
    xy = torch.stack([x_preds, y_preds], dim=3)

    return xy, valid_top_vals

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
