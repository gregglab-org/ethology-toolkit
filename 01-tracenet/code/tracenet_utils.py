"""
tracenet_utils.py -- small helpers for the TRACE-net scripts.

  find_nan_gaps, lerp, fill_nan_gaps, num: copied unchanged from the lab's original mouse_data_utils.py
  override_settings, require, save_json, save_loss_plot: the same helpers as 00-vision/code/training_utils.py
  (command-line settings, required settings, files). Kept in a file with a different name so the
  vision and TRACE-net code can be used in one Python session without their modules colliding.
"""

import json
import sys
import numpy as np
import torch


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


def override_settings(settings):
    """
    Let command-line options of the form --NAME value replace UPPER_CASE settings,
    e.g. --STEPS 1000 --RAW_TRACKING_FOLDER path/to/tracks. Pass globals(). Does nothing when the
    script is run line by line (no command-line options).
    """
    args = sys.argv[1:]
    if len(args) % 2 != 0:
        raise ValueError('Command-line options must come in pairs: --NAME value')
    for name, value in zip(args[::2], args[1::2]):
        name = name.lstrip('-')
        if name not in settings or not name.isupper():
            raise ValueError(f'Unknown setting {name}')
        old = settings[name]
        if isinstance(old, bool):
            value = value.lower() in ('1', 'true', 'yes')
        elif isinstance(old, int):
            value = int(value)
        elif isinstance(old, float):
            value = float(value)
        settings[name] = value
        print(f'Setting {name} = {value!r}')


def require(settings, names):
    """Stop with a clear message if any of these settings is still empty. Pass globals()."""
    missing = [name for name in names if not settings[name]]
    if missing:
        raise ValueError(f"Not set: {', '.join(missing)}. Give them on the command line (--NAME value) "
                         f"or, when running line by line, fill them in at the top of the script.")


def save_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=1)


def save_loss_plot(path, losses, val_history=()):
    """Log training loss (smoothed) and validation loss against optimizer steps, as a PNG."""
    # A stand-alone figure: writes the file without opening a window or changing
    # the plotting setup of an interactive session
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    if len(losses) > 0:
        logloss = np.log(np.array(losses))
        window = max(1, min(500, len(losses) // 10))
        smooth = np.convolve(logloss, np.ones(window) / window, mode='valid')
        ax.plot(np.arange(len(smooth)) + window, smooth, label='training (smoothed)')
    if len(val_history) > 0:
        steps, vals = zip(*val_history)
        ax.plot(steps, np.log(vals), 'o-', label='validation')
    ax.set_xlabel('optimizer step')
    ax.set_ylabel('log loss')
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
