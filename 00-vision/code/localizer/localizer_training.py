# localizer_training.py -- train the localizer (stage 1: finds the animal in a small,
# downsampled view of the arena).
#
# Adapted from ../../original_code/localizer/localizer_training.py (the code used for the paper). The training
# itself is unchanged: Adam (learning rate 1e-4),
# batches of 3 with gradients added over 2 batches before each step, Gaussian noise (SD 0.02) on
# 75% of batches, the weighted map loss multiframe_MSE, 3 input frames -> 1 output frame.
# Videos are split into train / validation / test (partition.py) and evaluated each epoch; training
# starts fresh unless RESUME_FROM is set.
#
# Run line by line / chunk by chunk (e.g. RStudio), or from the command line:
#     python run_training.py localizer --LABEL_FOLDER path/to/labels --SAVE_FOLDER path/to/models --EPOCHS 5
# (any UPPER_CASE setting below can be given that way).

import os
import sys
import time
import gc
import numpy as np
import torch

# ======================================================================
# Settings
# ======================================================================
# The UPPER_CASE names below are this script's settings. The values written here are defaults:
#  - from the command line, --NAME value replaces any of them (read by training_utils.override_settings);
#  - running line by line (e.g. RStudio), edit them here. Paths left '' must be filled in.

# Folders
LABEL_FOLDER = ''            # labelled data, as read by data_source.read_labels (required)
SAVE_FOLDER = ''             # '' = 00-vision/models, where inference.py looks for the weights
MODEL_NAME = 'localizer'     # files: <MODEL_NAME>.pt (final), _current.pt (each epoch), _best.pt (lowest validation loss)
RESUME_FROM = ''             # path of a checkpoint to continue from; '' = start from scratch

# Held-out data (fractions of labelled frames; 0 and 0 = train on everything, as in the original)
VAL_FRACTION = 0.1
TEST_FRACTION = 0.1
SPLIT_BY = 'video'           # 'video' or 'run' (run of consecutive labelled frames); see partition.py
SPLIT_SEED = 0

# Model input / output (frames in time)
NFRAMES_INPUT = 3
NFRAMES_OUTPUT = 1

# Training (original values)
BATCH_SIZE = 3
ACCUMULATE = 2               # batches whose gradients are added before each optimizer step
LEARNING_RATE = 1e-4
NOISE_PROB = 0.75            # fraction of batches that get Gaussian pixel noise
NOISE_SD = 0.02
EPOCHS = 10                  # passes over the training set in this run
MAX_STEPS = 0                # stop after this many optimizer steps (0 = no limit); for quick tests

# Running
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_WORKERS = 4              # data-loading processes
PRINT_EVERY = 10             # batches between progress lines
TRACE_MODEL = True           # compile the model with torch.jit.trace, as in the original (faster)

# The 00-vision/code folder (holding data_source.py etc.). Found automatically when this file is run;
# when running line by line, set it by hand.
CODE_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if '__file__' in globals() else ''

# ======================================================================
# Setup
# ======================================================================

if not CODE_FOLDER:
    raise ValueError('Set CODE_FOLDER (in Settings) to the 00-vision/code folder of this repository')
sys.path.insert(0, CODE_FOLDER)
import data_source, crop_settings, skeleton, partition, training_utils
import localizer.localizer_dataset as Data
from localizer.localizer_architecture import LocalizerMultiframeModel, coords_from_maps_topk, multiframe_MSE
from utils import num

training_utils.override_settings(globals())   # command-line options, if any
training_utils.require(globals(), ['LABEL_FOLDER'])

# Started directly from the command line on Windows (python ..._training.py), each data-loading
# worker would re-run this file and stop with an error when it reaches the data loader.
# run_training.py avoids that and keeps parallel loading; here, fall back to loading in this process.
if __name__ == '__main__' and '__file__' in globals() and sys.platform.startswith('win') and NUM_WORKERS > 0:
    print('Started directly on Windows: using NUM_WORKERS = 0 (use run_training.py for parallel loading)')
    NUM_WORKERS = 0

torch.set_float32_matmul_precision('high')
SAVE_FOLDER = SAVE_FOLDER or os.path.join(os.path.dirname(CODE_FOLDER), 'models')
os.makedirs(SAVE_FOLDER, exist_ok=True)
save_path = lambda suffix: os.path.join(SAVE_FOLDER, MODEL_NAME + suffix)

# Crop settings and keypoint names, stored in every checkpoint for inference
model_info = training_utils.model_info(crop_settings, skeleton)

# ----------------------------------------------------------------------
# Data: read labels, split, build datasets
# ----------------------------------------------------------------------

keypoint_labels, landmark_labels = data_source.read_labels(LABEL_FOLDER)

# The split file is shared with the keypoint model if both save to the same folder
train_labels, val_labels, test_labels = partition.split_labels(
    keypoint_labels, VAL_FRACTION, TEST_FRACTION, split_by=SPLIT_BY, seed=SPLIT_SEED,
    split_file=os.path.join(SAVE_FOLDER, 'split.json'))

def make_dataset(labels, augment):
    return Data.MouseMultiframeLocalizerDataset(
        labels, landmark_labels, data_source.load_frames, crop_settings.localizer_crop,
        skeleton.N_KEYPOINTS, skeleton.LEFT_RIGHT_PAIRS,
        nframes_input=NFRAMES_INPUT, nframes_output=NFRAMES_OUTPUT, augment=augment)

train_set = make_dataset(train_labels, augment=True)
train_loader = training_utils.make_loader(train_set, BATCH_SIZE, True, NUM_WORKERS, DEVICE)
val_loader = training_utils.make_loader(make_dataset(val_labels, False), BATCH_SIZE, False, NUM_WORKERS, DEVICE) \
    if len(val_labels) > 0 else None
test_loader = training_utils.make_loader(make_dataset(test_labels, False), BATCH_SIZE, False, 0, DEVICE) \
    if len(test_labels) > 0 else None

# ----------------------------------------------------------------------
# Model and optimizer
# ----------------------------------------------------------------------

# (One output map for the whole animal, so the model does not depend on the skeleton)
localizer_model = LocalizerMultiframeModel().to(DEVICE)
optimizer = torch.optim.Adam(localizer_model.parameters(), lr=LEARNING_RATE)

losses = []          # training loss at each optimizer step
val_history = []     # (step, validation loss) after each epoch
step = 0
best_val = np.inf
if RESUME_FROM:
    checkpt = torch.load(RESUME_FROM)
    localizer_model.load_state_dict(checkpt['model_state_dict'])
    optimizer.load_state_dict(checkpt['optimizer_state_dict'])
    losses = checkpt.get('losses', [])
    val_history = checkpt.get('val_history', [])
    step = checkpt.get('step', 0)
    best_val = min([v for s, v in val_history], default=np.inf)
    print(f'Resumed from {RESUME_FROM} (step {step})')

if TRACE_MODEL:
    x, y, c, w = train_set.make_random_batch(BATCH_SIZE)
    localizer_model = torch.jit.trace(localizer_model, x.to(DEVICE))

# ----------------------------------------------------------------------
# Accuracy measures (from the original progress printout)
# ----------------------------------------------------------------------

def localizer_metrics(yhat, coords, w):
    """
    dist: distance between the centre of the predicted peaks and the centre of the labelled
          keypoints (network-input pixels); missing when no peak is confident (> 0.5)
    conf: confidence of the peaks
    """
    coords_list, conf_list = [], []
    for i in range(coords.shape[1]):
        # Up to one peak per keypoint in the single map
        pred_coords, conf = coords_from_maps_topk(yhat[:,:,i], wsize=3, k_guesses=skeleton.N_KEYPOINTS)
        coords_list += [pred_coords[:,0,:]]
        conf_list += [conf[:,0,:]]
    pred_coords = torch.stack(coords_list, dim=1)
    pred_conf = torch.stack(conf_list, dim=1)
    pred_coords[pred_conf < 0.5] = torch.nan
    pred_conf[pred_conf < -1] = torch.nan

    true_com = torch.nanmean(coords, dim=2)
    pred_com = torch.nanmean(pred_coords, dim=2)
    dist = torch.linalg.norm(true_com - pred_com, dim=2)
    return {'dist': num(dist).ravel(), 'conf': num(pred_conf).ravel()}

# ======================================================================
# Training
# ======================================================================

print(f'Training on {DEVICE}: {len(train_set)} labelled frames, '
      f'{len(train_loader)} batches of {BATCH_SIZE} per epoch, one step per {ACCUMULATE} batches')

for epoch in range(EPOCHS):

    tic = time.time()
    optimizer.zero_grad()
    batch_losses = []
    for batch_idx, (x, y, coords, w) in enumerate(train_loader):

        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        coords, w = coords.to(DEVICE, non_blocking=True), w.to(DEVICE, non_blocking=True)

        if np.random.uniform() < NOISE_PROB:
            noise = torch.normal(0, NOISE_SD, x.shape, device=DEVICE)
            x = x + noise

        yhat = localizer_model(x)
        loss = multiframe_MSE(y, yhat, w)
        loss.backward()
        batch_losses.append(loss.item())

        # Gradients from ACCUMULATE batches are added, then one optimizer step
        if (batch_idx + 1) % ACCUMULATE == 0:
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            losses.append(float(np.mean(batch_losses)))
            batch_losses = []

        if (batch_idx + 1) % PRINT_EVERY == 0:
            m = localizer_metrics(yhat.detach(), coords, w)
            print(f'epoch {epoch} batch {batch_idx + 1}/{len(train_loader)} step {step} | '
                  f'loss {np.mean(losses[-max(1, PRINT_EVERY // ACCUMULATE):]):.5f} | {training_utils.describe(m)}')

        if (batch_idx + 1) % 100 == 0 and DEVICE == 'cuda':
            torch.cuda.empty_cache()
            gc.collect()

        if MAX_STEPS and step >= MAX_STEPS:
            break

    ms_per_batch = (time.time() - tic) / (batch_idx + 1) * 1000
    print(f'Epoch {epoch} done: {ms_per_batch:.0f} ms per batch')

    # Held-out data: loss and accuracy without augmentation
    if val_loader is not None:
        val_loss, val_m = training_utils.evaluate(localizer_model, val_loader, multiframe_MSE, localizer_metrics, DEVICE)
        val_history.append((step, val_loss))
        print(f'  validation | loss {val_loss:.5f} | {training_utils.describe(val_m)}')
        if val_loss < best_val:
            best_val = val_loss
            training_utils.save_checkpoint(save_path('_best.pt'), localizer_model, optimizer, step=step, **model_info)
            print(f'  new best validation loss: saved {MODEL_NAME}_best.pt')

    training_utils.save_checkpoint(save_path('_current.pt'), localizer_model, optimizer,
                                   step=step, losses=losses, val_history=val_history, **model_info)
    training_utils.save_loss_plot(save_path('_loss.png'), losses, val_history)

    if MAX_STEPS and step >= MAX_STEPS:
        print(f'Reached MAX_STEPS = {MAX_STEPS}')
        break

training_utils.save_checkpoint(save_path('.pt'), localizer_model, optimizer,
                               step=step, losses=losses, val_history=val_history, **model_info)
print(f'Saved {save_path(".pt")}')

# ======================================================================
# Test set (frames never used for training or model selection)
# ======================================================================

if test_loader is not None:
    test_loss, test_m = training_utils.evaluate(localizer_model, test_loader, multiframe_MSE, localizer_metrics, DEVICE)
    print(f'Test | loss {test_loss:.5f} | {training_utils.describe(test_m)}')
    training_utils.save_json(save_path('_test.json'), {
        'step': step, 'loss': test_loss,
        **{f'{k}_mean': float(np.nanmean(v)) for k, v in test_m.items()}})

# --- Look at one training sample (run by hand) ---
# import matplotlib.pyplot as plt
# x, y, c, w = train_set.make_random_batch(1)
# plt.clf(); plt.imshow(num(x[0,0,NFRAMES_INPUT//2]), cmap='gray')
# plt.imshow(num(y[0,0,0]), alpha=0.4); plt.show()
