#!/usr/bin/env python3
"""
Segment-level causal Transformer for behavior grammar learning.

Predicts next MOTIF given:
- motif history
- location history
- duration (bucketed) history

Train / val / test split is done by SESSION FILE.
"""

import os
import glob
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import trange

# -----------------------
# Config
# -----------------------
SEGMENT_DIR = "data/segment_sequences"
WINDOW_SIZE = 64
BATCH_SIZE = 64
EPOCHS = 10
LR = 3e-4
DROPOUT = 0.2
SEED = 1234

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# Duration bucket edges (in frames)
DURATION_BINS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
# Duration-based loss weights (monotonic)
# index = duration bucket
DURATION_WEIGHTS = torch.tensor(
    [1.0, 1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.3, 2.7, 3.0, 3.5, 4.0],
    dtype=torch.float32,
)
OUT_DIR = Path("training_outputs/segment_model")
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(OUT_DIR / "config.json", "w") as f:
    json.dump(
        {
            "segment_dir": SEGMENT_DIR,
            "window_size": WINDOW_SIZE,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "lr": LR,
            "dropout": DROPOUT,
            "seed": SEED,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 4,
            "ff_dim": 512,
            "duration_bins": DURATION_BINS,
        },
        f,
        indent=2,
    )
# -----------------------
# Utils
# -----------------------
def bucket_duration(d):
    for i, b in enumerate(DURATION_BINS):
        if d <= b:
            return i
    return len(DURATION_BINS)

# -----------------------
# Dataset
# -----------------------
class SegmentWindowDataset(Dataset):
    def __init__(self, segment_files: List[Path], window_size: int):
        self.windows = []
        self.window_size = window_size

        for p in segment_files:
            segments = np.load(p, allow_pickle=True)
            motifs = np.array([s["motif"] for s in segments], dtype=np.int64)
            locs = np.array([s["location"] for s in segments], dtype=np.int64)
            durs = np.array(
                [bucket_duration(s["duration"]) for s in segments],
                dtype=np.int64,
            )

            if len(motifs) <= window_size:
                continue

            for i in range(len(motifs) - window_size):
                self.windows.append((
                    motifs[i:i+window_size],
                    locs[i:i+window_size],
                    durs[i:i+window_size],
                    motifs[i+1:i+window_size+1],  # next motif
                ))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        m, l, d, y = self.windows[idx]
        return (
            torch.from_numpy(m),
            torch.from_numpy(l),
            torch.from_numpy(d),
            torch.from_numpy(y),
        )

# -----------------------
# Model
# -----------------------
class SegmentTransformer(nn.Module):
    def __init__(
        self,
        num_motifs,
        num_locations,
        num_duration_bins,
        d_model=128,
        n_heads=4,
        n_layers=4,
        window_size=256,
        ff_dim=512,
        dropout=0.1,
    ):
        super().__init__()

        self.motif_emb = nn.Embedding(num_motifs, d_model)
        self.loc_emb = nn.Embedding(num_locations, d_model)
        self.dur_emb = nn.Embedding(num_duration_bins, d_model)

        self.pos = nn.Parameter(torch.zeros(1, window_size, d_model))
        self.emb_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            batch_first=True,
            dropout=dropout,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)
        self.head = nn.Linear(d_model, num_motifs)

    def forward(self, m, l, d):
        B, T = m.shape
        h = self.emb_drop(
            self.motif_emb(m)
            + self.loc_emb(l)
            + self.dur_emb(d)
            + self.pos[:, :T]
        )

        mask = torch.triu(
            torch.ones(T, T, device=m.device),
            diagonal=1
        ).bool()

        h = self.encoder(h, mask)
        return self.head(h)

# -----------------------
# Mouse-stratified split
# -----------------------
def _extract_mouse_id(path):
    """Extract a mouse ID from segment filename (first 1-3 digit numeric run)."""
    stem = Path(path).stem
    m = re.search(r'(?:^|[_\-])(\d{1,3})(?:[_\-]|$)', stem)
    if m:
        return m.group(1)
    nums = re.findall(r'(\d{1,3})', stem)
    return nums[0] if nums else stem


def split_segment_files_by_mouse(segment_files, train_frac=0.8, val_frac=0.1, seed=1234):
    rng = random.Random(seed)
    mouse_files = defaultdict(list)
    for p in segment_files:
        mid = _extract_mouse_id(p)
        mouse_files[mid].append(p)

    mouse_list = list(mouse_files.keys())
    rng.shuffle(mouse_list)
    n = len(mouse_list)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_mice = mouse_list[:n_train]
    val_mice = mouse_list[n_train : n_train + n_val]
    test_mice = mouse_list[n_train + n_val :]

    train_files = [p for mid in train_mice for p in mouse_files[mid]]
    val_files = [p for mid in val_mice for p in mouse_files[mid]]
    test_files = [p for mid in test_mice for p in mouse_files[mid]]
    return train_files, val_files, test_files

# -----------------------
# Metrics
# -----------------------
@torch.no_grad()
def topk_accuracy(logits, targets, k=3):
    topk = logits.topk(k, dim=-1).indices
    correct = (topk == targets.unsqueeze(-1)).any(dim=-1)
    return correct.float().mean().item()

# -----------------------
# Main
# -----------------------
def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    segment_files = sorted(Path(SEGMENT_DIR).glob("*.npy"))
    assert len(segment_files) > 0, "No segment files found"

    train_files, val_files, test_files = split_segment_files_by_mouse(
        segment_files, train_frac=0.8, val_frac=0.1, seed=SEED
    )
    with open(OUT_DIR / "splits.json", "w") as f:
        json.dump(
            {
                "train": [p.name for p in train_files],
                "val":   [p.name for p in val_files],
                "test":  [p.name for p in test_files],
            },
            f,
            indent=2,
        )
    print(f"Sessions: train={len(train_files)} val={len(val_files)} test={len(test_files)}")

    train_ds = SegmentWindowDataset(train_files, WINDOW_SIZE)
    val_ds   = SegmentWindowDataset(val_files, WINDOW_SIZE)
    test_ds  = SegmentWindowDataset(test_files, WINDOW_SIZE)

    print(f"Train windows: {len(train_ds):,}")
    print(f"Val windows:   {len(val_ds):,}")
    print(f"Test windows:  {len(test_ds):,}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE)

    # Infer vocabulary sizes from the actual segment data
    num_motifs = 0
    num_locations = 0
    for p in segment_files:
        segs = np.load(p, allow_pickle=True)
        for s in segs:
            motif_val = int(s["motif"])
            if motif_val >= 0:
                num_motifs = max(num_motifs, motif_val + 1)
            loc_val = int(s.get("location", -1))
            if loc_val >= 0:
                num_locations = max(num_locations, loc_val + 1)
    assert num_motifs > 0, "Could not infer num_motifs from segment data"
    assert num_locations > 0, "Could not infer num_locations from segment data"
    print(f"Inferred vocabulary: num_motifs={num_motifs}, num_locations={num_locations}")

    num_duration_bins = len(DURATION_BINS) + 1

    model = SegmentTransformer(
        num_motifs,
        num_locations,
        num_duration_bins,
        window_size=WINDOW_SIZE,
        dropout=DROPOUT,
    ).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    # Warmup for first 10% of steps, then cosine decay to zero
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=LR,
        steps_per_epoch=len(train_loader),
        epochs=EPOCHS,
        pct_start=0.1,
    )
    best_val_top3 = -1.0
    history = []
    for epoch in range(EPOCHS):
        model.train()
        epoch_losses = []
        pbar = trange(len(train_loader), desc=f"epoch {epoch}")
        for m, l, d, y in train_loader:
            m, l, d, y = m.to(DEVICE), l.to(DEVICE), d.to(DEVICE), y.to(DEVICE)

            logits = model(m, l, d)
            # Flatten everything
            logits_flat = logits.view(-1, num_motifs)
            targets_flat = y.view(-1)
            dur_flat = d.view(-1)

            # Per-token CE loss
            ce = F.cross_entropy(
                logits_flat,
                targets_flat,
                reduction="none",
            )

            # Duration weights
            w = DURATION_WEIGHTS.to(ce.device)[dur_flat]

            # Weighted loss (normalized)
            loss = (ce * w).sum() / w.sum().clamp_min(1.0)
            epoch_losses.append(loss.item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            scheduler.step()

            pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
            pbar.update(1)
        pbar.close()


        # Validation
        model.eval()
        acc1, acc3 = [], []

        with torch.no_grad():
            for m, l, d, y in val_loader:
                m, l, d, y = m.to(DEVICE), l.to(DEVICE), d.to(DEVICE), y.to(DEVICE)
                logits = model(m, l, d)

                # all positions — consistent with training objective
                logits_flat = logits.view(-1, num_motifs)
                targets_flat = y.view(-1)

                acc1.append((logits_flat.argmax(-1) == targets_flat).float().mean().item())
                acc3.append(
                    (logits_flat.topk(3, dim=-1).indices == targets_flat.unsqueeze(-1))
                    .any(dim=-1)
                    .float()
                    .mean()
                    .item()
                )

        epoch_stats = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)),
            "val_top1": float(np.mean(acc1)),
            "val_top3": float(np.mean(acc3)),
        }
        history.append(epoch_stats)
        if epoch_stats["val_top3"] > best_val_top3:
            best_val_top3 = epoch_stats["val_top3"]

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": opt.state_dict(),
                    "epoch": epoch,
                    "val_top3": best_val_top3,
                    "config": {
                        "window_size": WINDOW_SIZE,
                        "num_motifs": num_motifs,
                        "num_locations": num_locations,
                        "num_duration_bins": num_duration_bins,
                        "d_model": 128,
                        "n_heads": 4,
                        "n_layers": 4,
                        "ff_dim": 512,
                        "dropout": DROPOUT,
                    },
                },
                OUT_DIR / "best_model.pt",
            )        
        print(
            f"Epoch {epoch} | "
            f"Train Loss: {np.mean(epoch_losses):.3f} | "
            f"Val Top-1: {np.mean(acc1):.3f} | "
            f"Val Top-3: {np.mean(acc3):.3f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e}"
        )
        with open(OUT_DIR / "training_metrics.json", "w") as f:
            json.dump(history, f, indent=2)
    # end of training loop

    # Test evaluation (final model)
    model.eval()
    test_acc1, test_acc3 = [], []
    with torch.no_grad():
        for m, l, d, y in test_loader:
            m, l, d, y = m.to(DEVICE), l.to(DEVICE), d.to(DEVICE), y.to(DEVICE)
            logits = model(m, l, d)
            logits_flat = logits.view(-1, num_motifs)
            targets_flat = y.view(-1)
            test_acc1.append((logits_flat.argmax(-1) == targets_flat).float().mean().item())
            test_acc3.append(
                (logits_flat.topk(3, dim=-1).indices == targets_flat.unsqueeze(-1))
                .any(dim=-1)
                .float()
                .mean()
                .item()
            )
    print(
        f"Test Top-1: {np.mean(test_acc1):.3f} | "
        f"Test Top-3: {np.mean(test_acc3):.3f}"
    )

    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": opt.state_dict(),
            "epoch": EPOCHS - 1,
            "config": {
                "window_size": WINDOW_SIZE,
                "num_motifs": num_motifs,
                "num_locations": num_locations,
                "num_duration_bins": num_duration_bins,
                "d_model": 128,
                "n_heads": 4,
                "n_layers": 4,
                "ff_dim": 512,
                "dropout": DROPOUT,
            },
        },
        OUT_DIR / "last_model.pt",
    )
if __name__ == "__main__":
    main()
