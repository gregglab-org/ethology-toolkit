"""
training_utils.py -- small helpers shared by localizer_training.py and keypoint_training.py:
command-line settings, data loaders, evaluation on held-out data, checkpoints, loss plot.

New for the rewrite; the training logic itself (noise, loss, gradient accumulation,
optimizer) stays in the training scripts, as in the original.
"""

import json
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader


def override_settings(settings):
    """
    Let command-line options of the form --NAME value replace UPPER_CASE settings,
    e.g. --EPOCHS 2 --LABEL_FOLDER path/to/labels. Pass globals(). Does nothing when the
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


def make_loader(dataset, batch_size, shuffle, num_workers, device):
    """DataLoader with the original options (pinned memory, workers kept alive between epochs)."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      persistent_workers=num_workers > 0, pin_memory=(device == 'cuda'))


def evaluate(model, loader, loss_fn, metrics_fn, device):
    """
    Run the model on held-out data (no augmentation, no noise, no gradients).
    Returns the mean loss and, for each metric, all values joined into one array.
    """
    total_loss, n = 0.0, 0
    collected = {}
    with torch.no_grad():
        for x, y, coords, w in loader:
            x, y = x.to(device), y.to(device)
            coords, w = coords.to(device), w.to(device)
            yhat = model(x)
            total_loss += loss_fn(y, yhat, w).item() * len(x)
            n += len(x)
            for name, values in metrics_fn(yhat, coords, w).items():
                collected.setdefault(name, []).append(values)
    metrics = {name: np.concatenate(v) for name, v in collected.items()}
    return total_loss / n, metrics


def describe(metrics):
    """One line: mean (max) of each metric, ignoring missing values."""
    parts = []
    for name, v in metrics.items():
        if np.all(np.isnan(v)):
            parts.append(f'{name} -')
        else:
            parts.append(f'{name} {np.nanmean(v):.2f} (max {np.nanmax(v):.2f})')
    return ', '.join(parts)


def save_checkpoint(path, model, optimizer, **extra):
    """Same two entries as the original checkpoints (so inference can load them), plus extras."""
    checkpoint = {'model_state_dict': model.state_dict(),
                  'optimizer_state_dict': optimizer.state_dict()}
    checkpoint.update(extra)
    torch.save(checkpoint, path)


def model_info(crop_settings, skeleton):
    """
    Saved inside every checkpoint, so inference can use exactly the settings the model was
    trained with: the full text of crop_settings.py and the keypoint names from config.yaml.
    """
    with open(crop_settings.__file__) as f:
        source = f.read()
    return {'crop_settings_source': source, 'keypoint_names': list(skeleton.KEYPOINT_NAMES)}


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
