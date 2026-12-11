# tracenet_training.py -- train TRACE-net to correct raw vision keypoint tracks.
#
# Self-supervised: no hand labels. Raw vision tracks are cleaned with heuristic rules
# (heuristic_cleaning.py) and become the targets; the inputs are the same clips made worse with
# synthetic errors (augmentation.py). The network learns to undo the errors, and then also fixes
# the real ones.
#
# Adapted from ../original_code/pointnet_training.py (the code used for the paper; "PointNet" was
# TRACE-net's working name).
# The training is unchanged: clips of 24 (75%) or 32 frames, batches of 16, Adam with the learning
# rate rising from 0 to 2e-4 over 3,000 steps and then x0.95 every 25,000 steps, gradient norm
# clipped at 1 (0.25 after 1,000 steps), loss = mean over the 5 output stages + the last stage again,
# stage loss terms weighted 1 (position), 1/25 (rigid distances), 1/50 (smooth motion); targets are
# points with confidence >= 0.65, inputs keep points >= 0.35.
# Raw inputs are used in a fraction of clips (RAW_INPUT_FRACTION; 0 reproduces the paper's training).
# A fraction of sessions is held out for validation; training starts fresh unless RESUME_FROM is set.
#
# Run line by line / chunk by chunk (e.g. RStudio), or from the command line:
#     python tracenet_training.py --RAW_TRACKING_FOLDER path/to/raw_vision --STEPS 200000
# (no data-loading workers are used, so it can be started directly on any system).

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
#  - from the command line, --NAME value replaces any of them (read by tracenet_utils.override_settings);
#  - running line by line (e.g. RStudio), edit them here. Paths left '' must be filled in.
# Keypoint-specific settings (which points are free, loss weights, swap probabilities, model size)
# are in tracenet_settings.py.

# Data and output
RAW_TRACKING_FOLDER = ''      # raw vision tracks, as read by tracenet_data.list_sessions (required)
SAVE_FOLDER = ''              # '' = 01-tracenet/models
MODEL_NAME = 'tracenet'       # files: <MODEL_NAME>.pt (latest, saved every SAVE_EVERY steps), _best.pt, _loss.png
RESUME_FROM = ''              # checkpoint to continue from; '' = start from scratch

# Sessions
VAL_FRACTION = 0.1            # fraction of sessions held out for validation (0 = train on all, as the original)
SPLIT_SEED = 0
SESSIONS_IN_MEMORY = 0        # 0 = load (and clean) all training sessions; otherwise keep this many in memory
REFRESH_EVERY = 2500          # ...and replace one of them with another session every this many steps

# Raw inputs (new). Fraction of training clips whose input keeps the points that heuristic cleaning
# removed (raw vision values with confidence >= INPUT_CONF), so the network also learns from real vision
# mistakes; targets are always cleaned. 0 = inputs always cleaned: reproduces the paper's training.
RAW_INPUT_FRACTION = 0.5

# Training (original values)
STEPS = 200000                # optimizer steps in this run
BATCH_SIZE = 16
INPUT_CONF = 0.35             # input points need at least this confidence
TARGET_CONF = 0.65            # target points need at least this confidence
NOISE_SCALE = (0.05, 0.5)     # size of large errors, relative to body size
JITTER_SCALE = (0.0, 0.1)     # size of small jitter, relative to body size
PEAK_LR = 2e-4
WARMUP_STEPS = 3000
LR_DECAY = 0.95               # multiply the learning rate by this...
LR_DECAY_EVERY = 25000        # ...every this many steps
LOSS_WEIGHTS = (1, 1/25, 1/50)  # position, rigid distances, smooth motion

# Running
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
PRINT_EVERY = 100             # steps between progress lines
SAVE_EVERY = 5000             # steps between checkpoints (and validation)
VAL_BATCHES = 20              # fixed validation batches (made once, with the same augmentation)

# The 01-tracenet/code folder (this file's folder). Found automatically when this file is run;
# when running line by line, set it by hand.
CODE_FOLDER = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else ''

# ======================================================================
# Setup
# ======================================================================

if not CODE_FOLDER:
    raise ValueError('Set CODE_FOLDER (in Settings) to the 01-tracenet/code folder of this repository')
sys.path.insert(0, CODE_FOLDER)
import tracenet_settings as S
import tracenet_data
from heuristic_cleaning import clean_tracks
from augmentation import make_batch
from tracenet_architecture import PointCorrectionNet, layer_loss
import tracenet_utils
from tracenet_utils import num

tracenet_utils.override_settings(globals())   # command-line options, if any
tracenet_utils.require(globals(), ['RAW_TRACKING_FOLDER'])

SAVE_FOLDER = SAVE_FOLDER or os.path.join(os.path.dirname(CODE_FOLDER), 'models')
os.makedirs(SAVE_FOLDER, exist_ok=True)
save_path = lambda suffix: os.path.join(SAVE_FOLDER, MODEL_NAME + suffix)


def load_session(session):
    """Read one session's raw tracks and clean them. None if the animal never came out.
    Keeps the raw coordinates plus a mask of the points cleaning removed (the cleaned track is
    the raw track with those points set to NaN), so inputs can be raw or cleaned."""
    xy, confidence = tracenet_data.read_tracks(session)
    result = clean_tracks(xy, confidence, S.CORE, S.idx(S.EMERGE_POINT), S.MIN_CONFIDENT_FRAMES,
                          conf_thresh=S.CLEAN_CONF, high_conf_thresh=S.CLEAN_HIGH_CONF, return_mask=True)
    if result is None:
        return None
    cleaned, clean_mask = result
    return {'xy': xy, 'clean_mask': clean_mask, 'conf': confidence}


def load_sessions(sessions, n):
    """Load and clean sessions in random order until n are usable (or all have been tried)."""
    data = []
    for session in np.random.permutation(sessions):
        t = time.time()
        d = load_session(session)
        status = 'skipped (animal did not come out)' if d is None else f'{time.time() - t:.0f} s'
        print(f'  {os.path.relpath(session, RAW_TRACKING_FOLDER)}: {status}')
        if d is not None:
            data.append(d)
        if len(data) >= n:
            break
        gc.collect()
    return data

# ----------------------------------------------------------------------
# Sessions: split, load, clean
# ----------------------------------------------------------------------

sessions = tracenet_data.list_sessions(RAW_TRACKING_FOLDER)
rng = np.random.default_rng(SPLIT_SEED)
order = rng.permutation(len(sessions))
n_val = int(round(VAL_FRACTION * len(sessions)))
if VAL_FRACTION > 0 and len(sessions) > 1:
    n_val = max(n_val, 1)
val_sessions = [sessions[i] for i in order[:n_val]]
train_sessions = [sessions[i] for i in order[n_val:]]
tracenet_utils.save_json(save_path('_sessions.json'), {'train': train_sessions, 'validation': val_sessions})
print(f'{len(sessions)} sessions: {len(train_sessions)} for training, {len(val_sessions)} for validation')

print('Loading and cleaning training sessions:')
n_load = SESSIONS_IN_MEMORY if SESSIONS_IN_MEMORY > 0 else len(train_sessions)
train_data_list = load_sessions(train_sessions, n_load)
if len(train_data_list) == 0:
    raise ValueError('No usable training sessions')

val_batches = []
if val_sessions:
    print('Loading and cleaning validation sessions:')
    val_data_list = load_sessions(val_sessions, len(val_sessions))
    if val_data_list:
        # A fixed set of validation batches, made once (random state restored afterwards)
        state = np.random.get_state()
        np.random.seed(SPLIT_SEED)
        for b in range(VAL_BATCHES):
            n = S.CONTEXT_FRAMES[1] if np.random.uniform() < S.CONTEXT_32_PROB else S.CONTEXT_FRAMES[0]
            val_batches.append(make_batch(val_data_list, bsize=BATCH_SIZE, nframes=n,
                                          input_conf_thresh=INPUT_CONF, output_conf_thresh=TARGET_CONF,
                                          noise_scale_range=NOISE_SCALE, jitter_scale_range=JITTER_SCALE,
                                          raw_input_fraction=RAW_INPUT_FRACTION, device=DEVICE))
        np.random.set_state(state)
        del val_data_list

# ----------------------------------------------------------------------
# Model, optimizer, loss settings
# ----------------------------------------------------------------------

pointnet = PointCorrectionNet(
  frame_emb_dim=S.MODEL_DIM,
  mlp_middle_dim=S.MODEL_DIM,
  mix_dim=S.MODEL_DIM,
  max_frames=S.MAX_FRAMES,
  npoints=S.N_KEYPOINTS
).to(DEVICE)
optimizer = torch.optim.Adam(pointnet.parameters(), lr=0.0001)

# Keypoint-specific loss settings (tracenet_settings.py), as tensors / index pairs
part_weights = torch.tensor([S.PART_WEIGHTS.get(n, 1) for n in S.KEYPOINT_NAMES],
                            device=DEVICE, dtype=torch.float32)[None,None]
accel_weights = torch.tensor([S.ACCEL_WEIGHTS.get(n, 1) for n in S.KEYPOINT_NAMES], device=DEVICE)
rigid_groups = [([(S.idx(a), S.idx(b)) for a, b in pairs], w) for pairs, w in S.RIGID_PAIR_GROUPS]
loss_weights = torch.tensor(LOSS_WEIGHTS, device=DEVICE, dtype=torch.float32)

step = 0
losses = []
val_history = []
if RESUME_FROM:
    checkpt = torch.load(RESUME_FROM, map_location=DEVICE)
    pointnet.load_state_dict(checkpt['model_state_dict'])
    optimizer.load_state_dict(checkpt['optimizer_state_dict'])
    step = checkpt.get('step', 0)
    losses = checkpt.get('losses', [])
    val_history = checkpt.get('val_history', [])
    print(f'Resumed from {RESUME_FROM} (step {step})')
    if 'step' not in checkpt:
        print('  (this checkpoint has no step count, e.g. from the original code: counting restarts at 0, so the\n'
              '   learning-rate warm-up restarts too; set WARMUP_STEPS = 0 to keep the learning rate saved with it)')
best_val = min([v for s, v in val_history], default=np.inf)


def batch_loss(xy_input, xy_target, input_mask, target_mask, scales):
    """Run the network and compute the training loss (original computation)."""
    xy_out_list = pointnet(xy_input, input_mask)

    layer_losses = []
    for xy in xy_out_list:
        # each output is shorter than the input: trim the targets to match
        out_frames = xy.shape[1]
        target_frames = xy_target.shape[1]
        trim = (target_frames - out_frames) // 2
        target_trimmed = xy_target[:,trim:-trim]
        mask_trimmed = target_mask[:,trim:-trim]

        l = layer_loss(target_trimmed, xy, mask_trimmed, part_weights, scales,
                       rigid_groups, accel_weights, S.HUBER_PX)
        layer_losses += [torch.stack(l)]

    layer_losses = torch.stack(layer_losses) * loss_weights

    # Last layer is the most important: counted again on top of the mean
    loss = torch.mean(layer_losses) + layer_losses[-1].mean()

    # Distance from the last output to the targets, in pixels (for printing)
    with torch.no_grad():
        dists = (xy_out_list[-1] - target_trimmed).norm(dim=-1)
        dists[mask_trimmed < 0.5] = torch.nan
        dist = torch.nanmean(dists)
    return loss, layer_losses, dist


def checkpoint_extras():
    return {'step': step, 'losses': losses, 'val_history': val_history,
            'tracenet_settings': S.summary(), 'training_settings':
            {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, bool, tuple))}}

# ======================================================================
# Training
# ======================================================================

print(f'Training on {DEVICE} for {STEPS} steps (from step {step})')
tic = time.time()
recent = []
for i in range(STEPS):

    # Learning rate: rises linearly from 0 over the first WARMUP_STEPS
    if step < WARMUP_STEPS:
        for param_group in optimizer.param_groups:
            param_group['lr'] = step / WARMUP_STEPS * PEAK_LR

    context_size = S.CONTEXT_FRAMES[0] if np.random.uniform() < 1 - S.CONTEXT_32_PROB else S.CONTEXT_FRAMES[1]
    xy_input, xy_target, input_mask, target_mask, scales = make_batch(
      train_data_list,
      bsize=BATCH_SIZE, nframes=context_size,
      input_conf_thresh=INPUT_CONF, output_conf_thresh=TARGET_CONF,
      noise_scale_range=NOISE_SCALE, jitter_scale_range=JITTER_SCALE,
      raw_input_fraction=RAW_INPUT_FRACTION,
      device=DEVICE
    )

    loss, layer_losses, dist = batch_loss(xy_input, xy_target, input_mask, target_mask, scales)
    if torch.isnan(loss):
        print('nan loss: stopping')
        break

    loss.backward()
    cap = .25 if step > 1000 else 1
    grad_norm = torch.nn.utils.clip_grad_norm_(pointnet.parameters(), cap)
    optimizer.step()
    optimizer.zero_grad()
    step += 1

    losses.append(loss.item())
    recent.append([loss.item(), dist.item(), *(num(layer_losses[-1]) / num(loss_weights)), grad_norm.item()])

    if step % PRINT_EVERY == 0:
        l, d, pos, rigid, motion, g = np.nanmean(recent, axis=0)
        ms = (time.time() - tic) / len(recent) * 1000
        print(f'step {step} | loss {l:.5f} | dist {d:.1f} px | last stage: position {pos:.4f}, '
              f'rigid {rigid:.4f}, motion {motion:.4f} | grad {g:.2f} | '
              f'lr {optimizer.param_groups[0]["lr"]:.2e} | {ms:.0f} ms/step')
        recent = []
        tic = time.time()

    # Learning rate decay
    if step % LR_DECAY_EVERY == 0:
        for param_group in optimizer.param_groups:
            param_group['lr'] *= LR_DECAY
        print(f"learning rate now {optimizer.param_groups[0]['lr']:.2e}")

    # Validation and checkpoints
    if step % SAVE_EVERY == 0 or i == STEPS - 1:
        if val_batches:
            with torch.no_grad():
                vals = [batch_loss(*vb) for vb in val_batches]
            val_loss = float(np.mean([v[0].item() for v in vals]))
            val_dist = float(np.nanmean([v[2].item() for v in vals]))
            val_history.append((step, val_loss))
            print(f'  validation | loss {val_loss:.5f} | dist {val_dist:.1f} px')
            if val_loss < best_val:
                best_val = val_loss
                torch.save({'model_state_dict': pointnet.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(), **checkpoint_extras()},
                           save_path('_best.pt'))
                print(f'  new best validation loss: saved {MODEL_NAME}_best.pt')
        torch.save({'model_state_dict': pointnet.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(), **checkpoint_extras()},
                   save_path('.pt'))
        tracenet_utils.save_loss_plot(save_path('_loss.png'), losses, val_history)
        print(f'  saved {MODEL_NAME}.pt (step {step})')
        if DEVICE == 'cuda':
            torch.cuda.empty_cache()

    # With only some sessions in memory: every so often, swap one for another training session,
    # so the whole dataset is used without loading it all at once
    if SESSIONS_IN_MEMORY > 0 and step % REFRESH_EVERY == 0:
        replace = np.random.choice(len(train_data_list))
        new = load_sessions(train_sessions, 1)
        if new:
            train_data_list[replace] = new[0]
        gc.collect()

# --- Look at one example (run by hand) ---
# import matplotlib.pyplot as plt
# xy_input, xy_target, input_mask, target_mask, scales = make_batch(train_data_list, bsize=1, nframes=24, device=DEVICE)
# with torch.no_grad(): out = pointnet(xy_input, input_mask)[-1][0]
# f = 3   # frame of the output (input/target frame f + 3)
# tar = num(xy_target[0, f + 3]); tar[num(target_mask[0, f + 3]) == 0] = np.nan
# plt.clf(); plt.scatter(*num(xy_input[0, f + 3]).T, c='red', s=8, label='input')
# plt.scatter(*tar.T, c='black', s=8, label='target'); plt.scatter(*num(out[f]).T, c='green', s=8, label='output')
# plt.gca().set_aspect('equal'); plt.legend(); plt.show()
