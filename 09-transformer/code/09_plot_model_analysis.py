#!/usr/bin/env python3
"""
13_plot_model_analysis.py

Publication-quality figures from a trained segment-level transformer.
Run after: 11_train_segment_model.py

Usage:
    python 13_plot_model_analysis.py \
        --model_dir training_outputs/segment_model \
        --seg_dir   data/segment_sequences \
        --out_dir   figures/model_analysis

Outputs (PDF + PNG):
    training_curves.pdf          Loss and top-1/3 accuracy over epochs
    baseline_comparison.pdf      Model vs Markov-1 vs persistence baseline
    confusion_matrix.pdf         Predicted vs true motif on the test set
    per_motif_accuracy.pdf       Top-1 and top-3 accuracy broken down by motif
    motif_embeddings_umap.pdf    UMAP (or t-SNE) of learned motif embeddings
    location_embeddings_umap.pdf UMAP (or t-SNE) of learned location embeddings
    surprise_timeline.pdf        -log P(true next motif) over time, example sessions

Dependencies:
    Required : torch, numpy, matplotlib, seaborn, scipy
    Optional : umap-learn  (falls back to sklearn t-SNE if absent)
               networkx    (only needed for 12_plot_segment_analysis.py)
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import umap as umap_lib
    HAS_UMAP = True
except ImportError:
    from sklearn.manifold import TSNE
    HAS_UMAP = False
    print("umap-learn not installed — falling back to t-SNE for embedding plots.")
    print("Install with: pip install umap-learn")

# ── Duration bucketing — must match 11_train_segment_model.py ─────────────────

DURATION_BINS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
FRAME_MS = 125


def bucket_duration(d):
    for i, b in enumerate(DURATION_BINS):
        if d <= b:
            return i
    return len(DURATION_BINS)

# ── Model definition — must match 11_train_segment_model.py ───────────────────

class SegmentTransformer(nn.Module):
    def __init__(self, num_motifs, num_locations, num_duration_bins,
                 d_model=128, n_heads=4, n_layers=4, window_size=64, ff_dim=512):
        super().__init__()
        self.motif_emb = nn.Embedding(num_motifs, d_model)
        self.loc_emb   = nn.Embedding(num_locations, d_model)
        self.dur_emb   = nn.Embedding(num_duration_bins, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window_size, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=ff_dim, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)
        self.head = nn.Linear(d_model, num_motifs)

    def forward(self, m, l, d):
        B, T = m.shape
        h = (self.motif_emb(m) + self.loc_emb(l)
             + self.dur_emb(d) + self.pos[:, :T])
        mask = torch.triu(torch.ones(T, T, device=m.device), diagonal=1).bool()
        h = self.encoder(h, mask)
        return self.head(h)

# ── Utilities ─────────────────────────────────────────────────────────────────

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


def save_fig(fig, out_dir, name):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(Path(out_dir) / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    cfg  = ckpt["config"]
    model = SegmentTransformer(
        num_motifs=cfg["num_motifs"],
        num_locations=cfg["num_locations"],
        num_duration_bins=cfg["num_duration_bins"],
        d_model=cfg.get("d_model", 128),
        n_heads=cfg.get("n_heads", 4),
        n_layers=cfg.get("n_layers", 4),
        window_size=cfg.get("window_size", 64),
        ff_dim=cfg.get("ff_dim", 512),
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, cfg


def load_sessions(seg_dir, file_names):
    """Load segment arrays for a list of filenames."""
    sessions = []
    for name in file_names:
        p = Path(seg_dir) / name
        if not p.exists():
            continue
        segs = np.load(p, allow_pickle=True)
        if len(segs) > 0:
            sessions.append(segs)
    return sessions


def segs_to_arrays(segs):
    motifs = np.array([int(s["motif"])   for s in segs], dtype=np.int64)
    locs   = np.array([int(s["location"]) for s in segs], dtype=np.int64)
    durs   = np.array([bucket_duration(int(s["duration"])) for s in segs], dtype=np.int64)
    return motifs, locs, durs


def reduce_2d(vecs):
    """UMAP or t-SNE dimensionality reduction to 2D."""
    if HAS_UMAP:
        return umap_lib.UMAP(n_components=2, random_state=42).fit_transform(vecs)
    else:
        perp = min(30, len(vecs) - 1)
        return TSNE(n_components=2, random_state=42, perplexity=perp).fit_transform(vecs)

# ── Figure 1: Training curves ─────────────────────────────────────────────────

def plot_training_curves(metrics_path, out_dir):
    with open(metrics_path) as f:
        history = json.load(f)

    epochs     = [h["epoch"]      for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_top1   = [h["val_top1"]   for h in history]
    val_top3   = [h["val_top3"]   for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, train_loss, "o-", color="#2166ac", linewidth=1.8)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title("Training loss")
    sns.despine(ax=ax1)

    ax2.plot(epochs, val_top1, "o-",  color="#d6604d", linewidth=1.8, label="Top-1")
    ax2.plot(epochs, val_top3, "s--", color="#f4a582", linewidth=1.8, label="Top-3")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Validation accuracy")
    ax2.set_ylim(0, 1)
    ax2.legend(frameon=False)
    sns.despine(ax=ax2)

    fig.suptitle("Segment transformer training", fontsize=12, y=1.01)
    fig.tight_layout()
    save_fig(fig, out_dir, "training_curves")
    print("  training_curves.pdf  ✓")

# ── Figure 2: Baseline comparison ────────────────────────────────────────────

def _persistence_and_markov(train_sessions, test_sessions, window_size, num_motifs):
    """Return (persistence_top1, markov_top1) on test data."""
    T = np.zeros((num_motifs, num_motifs), dtype=float)
    for segs in train_sessions:
        motifs, _, _ = segs_to_arrays(segs)
        motifs_c = np.clip(motifs, 0, num_motifs - 1)
        for a, b in zip(motifs_c[:-1], motifs_c[1:]):
            T[a, b] += 1
    row_sums = T.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    markov_pred = (T / row_sums).argmax(axis=1)

    persist_ok = markov_ok = total = 0
    for segs in test_sessions:
        motifs, _, _ = segs_to_arrays(segs)
        if len(motifs) <= window_size:
            continue
        for i in range(window_size, len(motifs)):
            true = motifs[i]
            if true < 0:
                continue
            last = max(motifs[i - 1], 0)
            persist_ok += int(last == true)
            markov_ok  += int(markov_pred[min(last, num_motifs - 1)] == true)
            total += 1

    if total == 0:
        return 0.0, 0.0
    return persist_ok / total, markov_ok / total


def _model_accuracy(test_sessions, model, window_size, num_motifs):
    """Top-1 and top-3 accuracy of the model on test sessions."""
    top1_scores, top3_scores = [], []
    with torch.no_grad():
        for segs in test_sessions:
            motifs, locs, durs = segs_to_arrays(segs)
            if len(motifs) <= window_size:
                continue
            for i in range(0, len(motifs) - window_size - 1, window_size // 2):
                m_w = torch.tensor(motifs[i:i+window_size]).unsqueeze(0).to(DEVICE)
                l_w = torch.tensor(locs[i:i+window_size]).unsqueeze(0).to(DEVICE)
                d_w = torch.tensor(durs[i:i+window_size]).unsqueeze(0).to(DEVICE)
                y_w = torch.tensor(motifs[i+1:i+window_size+1]).to(DEVICE)
                m_w = m_w.clamp(0, num_motifs - 1)
                logits = model(m_w, l_w, d_w)[0]            # T × V
                valid  = y_w >= 0
                if not valid.any():
                    continue
                top1_scores.append(
                    (logits[valid].argmax(-1) == y_w[valid]).float().mean().item())
                top3_scores.append(
                    (logits[valid].topk(3, dim=-1).indices
                     == y_w[valid].unsqueeze(-1)).any(-1).float().mean().item())
    return (np.mean(top1_scores) if top1_scores else 0.0,
            np.mean(top3_scores) if top3_scores else 0.0)


def plot_baseline_comparison(train_sessions, test_sessions, model,
                             window_size, num_motifs, out_dir):
    print("  computing baselines …", end=" ", flush=True)
    persist, markov = _persistence_and_markov(
        train_sessions, test_sessions, window_size, num_motifs)
    print("done")
    print("  computing model accuracy on test set …", end=" ", flush=True)
    mdl_top1, mdl_top3 = _model_accuracy(test_sessions, model, window_size, num_motifs)
    print("done")

    methods     = ["Persistence\n(repeat last)", "Markov-1\n(trained)",
                   "Transformer\n(top-1)",        "Transformer\n(top-3)"]
    accuracies  = [persist, markov, mdl_top1, mdl_top3]
    bar_colors  = ["#d9d9d9", "#bdbdbd", "#2166ac", "#92c5de"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(methods, accuracies, color=bar_colors, edgecolor="white", width=0.55)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{acc:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, min(1.0, max(accuracies) * 1.3 + 0.05))
    ax.set_title("Next-motif prediction accuracy: model vs baselines")
    sns.despine(ax=ax)
    fig.tight_layout()
    save_fig(fig, out_dir, "baseline_comparison")
    print("  baseline_comparison.pdf  ✓")

# ── Figures 3 & 4: Confusion matrix + per-motif accuracy ─────────────────────

def collect_test_predictions(test_sessions, model, window_size, num_motifs):
    """Return (preds, targets, top3_hit) arrays collected from the test set."""
    all_preds   = []
    all_targets = []
    all_top3    = []
    stride = max(1, window_size // 4)
    with torch.no_grad():
        for segs in test_sessions:
            motifs, locs, durs = segs_to_arrays(segs)
            if len(motifs) <= window_size:
                continue
            for i in range(0, len(motifs) - window_size - 1, stride):
                m_w = torch.tensor(motifs[i:i+window_size]).unsqueeze(0).to(DEVICE)
                l_w = torch.tensor(locs[i:i+window_size]).unsqueeze(0).to(DEVICE)
                d_w = torch.tensor(durs[i:i+window_size]).unsqueeze(0).to(DEVICE)
                y_w = motifs[i+1:i+window_size+1]
                m_w = m_w.clamp(0, num_motifs - 1)
                logits = model(m_w, l_w, d_w)[0].cpu()    # T × V
                preds  = logits.argmax(-1).numpy()
                top3   = logits.topk(3, dim=-1).indices.numpy()
                for p, t3, true in zip(preds, top3, y_w):
                    if true >= 0:
                        all_preds.append(int(p))
                        all_targets.append(int(true))
                        all_top3.append(int(true in t3))
    return (np.array(all_preds, dtype=np.int64),
            np.array(all_targets, dtype=np.int64),
            np.array(all_top3,   dtype=np.int64))


def plot_confusion_matrix(preds, targets, out_dir):
    present = sorted(set(targets.tolist()))
    idx     = {m: i for i, m in enumerate(present)}
    n       = len(present)
    C = np.zeros((n, n), dtype=float)
    for p, t in zip(preds, targets):
        if p in idx:
            C[idx[t], idx[p]] += 1
    row_sums = C.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    C_norm  = C / row_sums
    labels  = [str(m) for m in present]

    fig, ax = plt.subplots(figsize=(max(9, n * 0.5), max(8, n * 0.5)))
    sns.heatmap(C_norm, ax=ax,
                xticklabels=labels, yticklabels=labels,
                cmap="Blues", vmin=0, vmax=1,
                square=True, linewidths=0.2,
                cbar_kws={"label": "Predicted fraction"})
    ax.set_xlabel("Predicted motif")
    ax.set_ylabel("True motif")
    ax.set_title("Confusion matrix  (test set, row-normalised)")
    fig.tight_layout()
    save_fig(fig, out_dir, "confusion_matrix")
    print("  confusion_matrix.pdf  ✓")


def plot_per_motif_accuracy(preds, targets, top3, out_dir):
    motif_top1 = defaultdict(list)
    motif_top3 = defaultdict(list)
    for p, t, t3 in zip(preds, targets, top3):
        motif_top1[t].append(int(p == t))
        motif_top3[t].append(int(t3))

    motif_ids = sorted(motif_top1.keys())
    acc1  = [np.mean(motif_top1[m]) for m in motif_ids]
    acc3  = [np.mean(motif_top3[m]) for m in motif_ids]
    ns    = [len(motif_top1[m])     for m in motif_ids]
    chance = 1.0 / len(motif_ids) if motif_ids else 0

    x = np.arange(len(motif_ids))
    w = 0.35
    fig, ax = plt.subplots(figsize=(max(10, len(motif_ids) * 0.55), 5))
    ax.bar(x - w/2, acc1, w, label="Top-1", color="#2166ac", alpha=0.85)
    ax.bar(x + w/2, acc3, w, label="Top-3", color="#92c5de", alpha=0.85)
    for i, (m, n) in enumerate(zip(motif_ids, ns)):
        ax.text(i, -0.06, f"n={n}", ha="center", va="top", fontsize=6, rotation=45)
    ax.axhline(chance, color="#d62728", linestyle="--", linewidth=1.2,
               label=f"Chance ({chance:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels([str(m) for m in motif_ids], fontsize=9)
    ax.set_xlabel("True motif ID")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-0.12, 1.05)
    ax.set_title("Per-motif prediction accuracy  (test set)")
    ax.legend(frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    save_fig(fig, out_dir, "per_motif_accuracy")
    print("  per_motif_accuracy.pdf  ✓")

# ── Figures 5 & 6: Embedding UMAP / t-SNE ────────────────────────────────────

LOC_LABELS = [
    "Tunnel", "Tunnel Zn",
    "Pot 1", "Pot 1 Zn",
    "Pot 2", "Pot 2 Zn",
    "Pot 3", "Pot 3 Zn",
    "Pot 4", "Pot 4 Zn",
    "Center", "Interm.", "Wall", "Unknown",
]


def plot_embedding_umap(model, num_motifs, num_locations, out_dir):
    method = "UMAP" if HAS_UMAP else "t-SNE"

    # ── Motif embeddings ──────────────────────────────────────────────────────
    motif_vecs = model.motif_emb.weight.detach().cpu().numpy()
    if len(motif_vecs) >= 3:
        coords = reduce_2d(motif_vecs)
        fig, ax = plt.subplots(figsize=(7, 6))
        sc = ax.scatter(coords[:, 0], coords[:, 1],
                        c=range(num_motifs), cmap="tab20",
                        s=130, alpha=0.9, edgecolors="white", linewidths=0.5)
        for i in range(num_motifs):
            ax.annotate(str(i), (coords[i, 0], coords[i, 1]),
                        fontsize=8, ha="center", va="bottom",
                        xytext=(0, 5), textcoords="offset points")
        ax.set_title(f"Motif embedding space  ({method})")
        ax.set_xlabel(f"{method}-1")
        ax.set_ylabel(f"{method}-2")
        sns.despine(ax=ax)
        fig.tight_layout()
        save_fig(fig, out_dir, "motif_embeddings_umap")
        print(f"  motif_embeddings_umap.pdf  ✓  ({method})")

    # ── Location embeddings ───────────────────────────────────────────────────
    loc_vecs = model.loc_emb.weight.detach().cpu().numpy()
    if len(loc_vecs) >= 3:
        coords = reduce_2d(loc_vecs)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(coords[:, 0], coords[:, 1],
                   c=range(num_locations), cmap="tab20b",
                   s=140, alpha=0.9, edgecolors="white", linewidths=0.5)
        for i in range(num_locations):
            label = LOC_LABELS[i] if i < len(LOC_LABELS) else str(i)
            ax.annotate(label, (coords[i, 0], coords[i, 1]),
                        fontsize=7, ha="center", va="bottom",
                        xytext=(0, 5), textcoords="offset points")
        ax.set_title(f"Location embedding space  ({method})")
        ax.set_xlabel(f"{method}-1")
        ax.set_ylabel(f"{method}-2")
        sns.despine(ax=ax)
        fig.tight_layout()
        save_fig(fig, out_dir, "location_embeddings_umap")
        print(f"  location_embeddings_umap.pdf  ✓  ({method})")

# ── Figure 7: Surprise timeline ───────────────────────────────────────────────

def plot_surprise_timeline(test_sessions, model, window_size, num_motifs,
                           out_dir, n_sessions=3):
    # Pick sessions from the middle of the length distribution for variety
    by_len = sorted(test_sessions, key=len)
    mid    = len(by_len) // 2
    selected = by_len[max(0, mid - n_sessions // 2): mid - n_sessions // 2 + n_sessions]
    if not selected:
        selected = by_len[:n_sessions]

    fig, axes = plt.subplots(len(selected), 1,
                             figsize=(14, max(5, len(selected) * 2.5)),
                             sharex=False)
    if len(selected) == 1:
        axes = [axes]

    smooth_k = 15  # rolling-average kernel width

    for ax, segs in zip(axes, selected):
        motifs, locs, durs = segs_to_arrays(segs)
        if len(motifs) <= window_size:
            ax.text(0.5, 0.5, "Session too short", transform=ax.transAxes, ha="center")
            continue

        cum_frames = np.concatenate([[0], np.cumsum([int(s["duration"]) for s in segs])])
        surprises = []
        times_s   = []

        with torch.no_grad():
            for i in range(window_size, len(motifs) - 1):
                true = int(motifs[i])
                if true < 0 or true >= num_motifs:
                    continue
                ctx_start = max(0, i - window_size)
                m_w = torch.tensor(motifs[ctx_start:i]).unsqueeze(0).to(DEVICE)
                l_w = torch.tensor(locs[ctx_start:i]).unsqueeze(0).to(DEVICE)
                d_w = torch.tensor(durs[ctx_start:i]).unsqueeze(0).to(DEVICE)
                T   = m_w.shape[1]
                if T < window_size:
                    pad = window_size - T
                    m_w = F.pad(m_w, (pad, 0))
                    l_w = F.pad(l_w, (pad, 0))
                    d_w = F.pad(d_w, (pad, 0))
                m_w = m_w.clamp(0, num_motifs - 1)
                log_p   = F.log_softmax(model(m_w, l_w, d_w)[0, -1], dim=-1)
                surprises.append(-log_p[true].item())
                times_s.append(float(cum_frames[i]) * FRAME_MS / 1000.0)

        if not surprises:
            continue

        surprises = np.array(surprises)
        times_s   = np.array(times_s)
        kernel    = np.ones(smooth_k) / smooth_k
        smoothed  = np.convolve(surprises, kernel, mode="same")

        ax.fill_between(times_s, surprises, alpha=0.18, color="#2166ac")
        ax.plot(times_s, smoothed, color="#2166ac", linewidth=1.6)
        ax.set_ylabel("−log P", fontsize=9)
        ax.set_title(f"{len(segs)} segments", fontsize=9)
        sns.despine(ax=ax)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Prediction surprise over time  (−log P of true next motif)",
                 fontsize=11, y=1.01)
    fig.tight_layout()
    save_fig(fig, out_dir, "surprise_timeline")
    print("  surprise_timeline.pdf  ✓")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="training_outputs/segment_model",
                        help="Directory containing best_model.pt, training_metrics.json, splits.json")
    parser.add_argument("--seg_dir", default="data/segment_sequences",
                        help="Directory containing *_segments.npy files")
    parser.add_argument("--out_dir", default="figures/model_analysis",
                        help="Output directory for figures")
    parser.add_argument("--checkpoint", default="best_model.pt",
                        help="Checkpoint filename within model_dir")
    parser.add_argument("--n_surprise", type=int, default=3,
                        help="Number of sessions in surprise timeline plot")
    args = parser.parse_args()

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

    model_dir    = Path(args.model_dir)
    ckpt_path    = model_dir / args.checkpoint
    metrics_path = model_dir / "training_metrics.json"
    splits_path  = model_dir / "splits.json"

    for p in [ckpt_path, metrics_path, splits_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    print(f"Loading model from {ckpt_path}  (device: {DEVICE}) ...")
    model, cfg = load_model(ckpt_path)
    num_motifs    = cfg["num_motifs"]
    num_locations = cfg["num_locations"]
    window_size   = cfg.get("window_size", 64)
    print(f"  num_motifs={num_motifs}  num_locations={num_locations}  window_size={window_size}")

    with open(splits_path) as f:
        splits = json.load(f)
    train_sessions = load_sessions(args.seg_dir, splits["train"])
    test_sessions  = load_sessions(args.seg_dir, splits["test"])
    print(f"  Sessions loaded: train={len(train_sessions)}  test={len(test_sessions)}")

    print(f"\nGenerating figures → {args.out_dir}/")
    plot_training_curves(metrics_path, args.out_dir)
    plot_baseline_comparison(train_sessions, test_sessions, model,
                             window_size, num_motifs, args.out_dir)

    print("  collecting test-set predictions …", end=" ", flush=True)
    preds, targets, top3 = collect_test_predictions(
        test_sessions, model, window_size, num_motifs)
    print(f"{len(preds):,} predictions collected")
    plot_confusion_matrix(preds, targets, args.out_dir)
    plot_per_motif_accuracy(preds, targets, top3, args.out_dir)

    plot_embedding_umap(model, num_motifs, num_locations, args.out_dir)

    print("  computing surprise timeline (may take a minute) …")
    plot_surprise_timeline(test_sessions, model, window_size, num_motifs,
                           args.out_dir, n_sessions=args.n_surprise)

    print(f"\nDone. All figures saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
