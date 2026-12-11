import matplotlib.pyplot as plt
import numpy as np
import torch
import pandas as pd
import re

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

def plot_mouse_lines(coords, linecol='white', lw=1):

    # Draw lines for different body parts
    def draw_lines(indices, color):
        x = coords[indices,0]
        y = coords[indices,1]
        plt.plot(x,y, color=color,lw=lw)
        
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
    plt.scatter(coords[:,0], coords[:,1], color=linecol, s=2)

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

def nanrange(x, axis=None):
    if axis is None:
        axis = tuple(range(len(x.shape)))
    return np.nanmin(x, axis=axis), np.nanmax(x,axis=axis)

def where_max(x):
    
    if type(x) is torch.Tensor:
      x = num(x)
    return np.where(x == np.nanmax(x))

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
