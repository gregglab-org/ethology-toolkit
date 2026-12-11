#!/usr/bin/env python3
"""
Script 21 — Fine-tuned grammar transformer classifier (5-class)

Identical to script 17 (fine-tuned 3-class), but trained on all five
metabolic states with no class filtering.

5-class labels (from state_map.json):
  0 = 24hr fast
  1 = 72hr fast
  2 = 72hr fast + 12hr refeed
  3 = 72hr fast + 1 week refeed
  4 = Fed

Ablation context for the 5-class task:
  Script 15: bag-of-motifs baseline         (frozen, mean-pool MLP)
  Script 19: grammar + attention            (frozen pretrained encoder)
  Script 21: grammar + attention, fine-tuned (pretrained encoder + fine-tuning)  ← this

Training strategy (matches script 17):
  Encoder (pretrained):        LR = 3e-5  — slow updates preserve learned grammar
  Attention pool + classifier: LR = 3e-4  — normal head LR
  Warmup (3 epochs) → cosine annealing
  Gradient clipping, label smoothing, inverse-frequency class weights

Outputs  (training_outputs/finetuned_classifier_5class/):
  best_model.pt          — encoder + attn + classifier states
  metrics.json           — test accuracy, macro F1, per-class metrics, confusion matrix
  training_history.json  — per-epoch loss / val-acc / LRs
  training_curves.pdf    — loss / val-acc / LR schedule
  confusion_matrix.pdf   — normalised confusion matrix (display-order: Fed→fasted→refed)
  per_class_metrics.pdf  — precision / recall / F1 bars per class
"""

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import matplotlib
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    "font.family":     "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":       6,
    "axes.titlesize":  7,
    "axes.labelsize":  6,
    "xtick.labelsize": 5,
    "ytick.labelsize": 5,
    "pdf.fonttype":    42,
    "ps.fonttype":     42,
    "axes.linewidth":  0.5,
    "axes.edgecolor":  "black",
    "lines.linewidth": 1.0,
    "axes.grid":       False,
})

# ============================================================
# CONFIG
# ============================================================
SPLIT_DIR         = Path("data/splits")
STATE_MAP_PATH    = Path("data/segment_windows/state_map.json")
GRAMMAR_MODEL_DIR = Path("training_outputs/segment_model")
OUT_DIR           = Path("training_outputs/finetuned_classifier_5class")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE    = 128
EPOCHS        = 40
LR_ENCODER    = 3e-5   # slow — preserves pretrained grammar representations
LR_HEAD       = 3e-4   # normal — same as scripts 07, 11, 17
WEIGHT_DECAY  = 1e-2
MAX_GRAD_NORM = 1.0    # gradient clipping
LABEL_SMOOTH  = 0.1
WARMUP_EPOCHS = 3
SEED          = 1234

LONG_DUR_BUCKET  = 7   # bucket index ≥ 7  →  raw duration > 64 frames
SHORT_DUR_BUCKET = 1   # bucket index ≤ 1  →  raw duration ≤ 2 frames

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ============================================================
# CLASS NAMES  (derived from state_map.json — same as script 15)
# ============================================================
with open(STATE_MAP_PATH) as f:
    STATE_MAP = json.load(f)

id_to_state = {v: k for k, v in STATE_MAP.items()}
NUM_STATES  = len(STATE_MAP)      # 5

SHORT_LABELS = {
    "Fed":                          "FED",
    "24hr fast":                    "24h FAST",
    "72hr fast":                    "72h FAST",
    "72hr fast + 12hr refeed":      "12h REFED",
    "72hr fast + 1 week refeed":    "1wk REFED",
}
CLASS_NAMES = [SHORT_LABELS.get(id_to_state[i], id_to_state[i]) for i in range(NUM_STATES)]
print(f"Classes ({NUM_STATES}): {CLASS_NAMES}")

# Confusion-matrix display order: Fed → fasted → refeeds
_DISPLAY_ORDER = [
    "Fed", "24hr fast", "72hr fast",
    "72hr fast + 12hr refeed", "72hr fast + 1 week refeed",
]
DISPLAY_IDX   = [STATE_MAP[n] for n in _DISPLAY_ORDER]
DISPLAY_NAMES = [SHORT_LABELS[n] for n in _DISPLAY_ORDER]

# ============================================================
# LOAD SPLITS  (no filtering — all 5 states)
# ============================================================
def load_npz(path):
    return np.load(path, allow_pickle=True)["data"]

train_data = load_npz(SPLIT_DIR / "train.npz")
val_data   = load_npz(SPLIT_DIR / "val.npz")
test_data  = load_npz(SPLIT_DIR / "test.npz")

print(f"Train windows: {len(train_data):,}")
print(f"Val windows:   {len(val_data):,}")
print(f"Test windows:  {len(test_data):,}")

train_dist = Counter(int(w["y_state"]) for w in train_data)
print("Train class distribution:", {CLASS_NAMES[k]: v for k, v in sorted(train_dist.items())})

# Inverse-frequency class weights
_counts      = np.array([train_dist[c] for c in range(NUM_STATES)], dtype=np.float32)
_weights     = len(train_data) / (NUM_STATES * _counts)
CLASS_WEIGHTS = torch.tensor(_weights, dtype=torch.float32)
print("Class weights:", {CLASS_NAMES[i]: f"{CLASS_WEIGHTS[i]:.3f}" for i in range(NUM_STATES)})

# ============================================================
# DATASET  (matches script 17 — motif + location + duration)
# ============================================================
class WindowDataset(Dataset):
    def __init__(self, windows):
        self.windows = windows

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        w = self.windows[idx]
        return (
            torch.tensor(w["X_motif"],    dtype=torch.long),
            torch.tensor(w["X_location"], dtype=torch.long),
            torch.tensor(w["X_duration"], dtype=torch.float32),
            torch.tensor(int(w["y_state"]), dtype=torch.long),
        )

train_loader = DataLoader(WindowDataset(train_data), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(WindowDataset(val_data),   batch_size=BATCH_SIZE)
test_loader  = DataLoader(WindowDataset(test_data),  batch_size=BATCH_SIZE)

# ============================================================
# LOAD PRETRAINED GRAMMAR MODEL
# ============================================================
grammar_ckpt = torch.load(
    GRAMMAR_MODEL_DIR / "best_model.pt", map_location=DEVICE, weights_only=False
)
grammar_cfg = grammar_ckpt["config"]

NUM_MOTIFS = grammar_cfg["num_motifs"]
NUM_LOC    = grammar_cfg["num_locations"]
NUM_DUR    = grammar_cfg["num_duration_bins"]
WINDOW     = grammar_cfg["window_size"]
D_MODEL    = grammar_cfg["d_model"]
FF_DIM     = grammar_cfg.get("ff_dim", 4 * D_MODEL)
N_HEADS    = grammar_cfg["n_heads"]
N_LAYERS   = grammar_cfg["n_layers"]
print(f"Architecture: D_MODEL={D_MODEL}, N_HEADS={N_HEADS}, N_LAYERS={N_LAYERS}, WINDOW={WINDOW}")

# ============================================================
# MODEL  (identical to script 17 — encoder NOT frozen)
# ============================================================
class GrammarTransformer(nn.Module):
    """Pretrained encoder weights loaded; gradients enabled for fine-tuning."""
    def __init__(self):
        super().__init__()
        self.motif_emb = nn.Embedding(NUM_MOTIFS, D_MODEL)
        self.loc_emb   = nn.Embedding(NUM_LOC,    D_MODEL)
        self.dur_emb   = nn.Embedding(NUM_DUR,    D_MODEL)
        self.pos = nn.Parameter(torch.zeros(1, WINDOW, D_MODEL))
        enc = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS,
            dim_feedforward=FF_DIM, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, N_LAYERS)

    def forward(self, m, l, d):
        T = m.shape[1]
        h = (
            self.motif_emb(m)
            + self.loc_emb(l)
            + self.dur_emb(d.long())
            + self.pos[:, :T]
        )
        mask = torch.triu(torch.ones(T, T, device=m.device), diagonal=1).bool()
        return self.encoder(h, mask)


class AttentionPooling(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.attn = nn.Linear(d_model, 1)

    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        return (weights * x).sum(dim=1)


NUM_DUR_FEATURES = 4
INPUT_DIM        = D_MODEL + NUM_DUR_FEATURES


class GrammarClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, NUM_STATES),
        )

    def forward(self, x):
        return self.net(x)


grammar_model = GrammarTransformer().to(DEVICE)
grammar_model.load_state_dict(grammar_ckpt["model_state"], strict=False)
# No requires_grad=False — encoder is fine-tuned, not frozen

attn_pool  = AttentionPooling(D_MODEL).to(DEVICE)
classifier = GrammarClassifier().to(DEVICE)

# Differential learning rates
optimizer = torch.optim.AdamW([
    {"params": grammar_model.parameters(),
     "lr": LR_ENCODER, "weight_decay": WEIGHT_DECAY},
    {"params": list(attn_pool.parameters()) + list(classifier.parameters()),
     "lr": LR_HEAD, "weight_decay": WEIGHT_DECAY},
])

# Linear warmup → cosine annealing
warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS
)
cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-7
)
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer, schedulers=[warmup, cosine], milestones=[WARMUP_EPOCHS]
)

# ============================================================
# TRAIN LOOP
# ============================================================
best_val_acc = 0.0
history      = []

for epoch in range(EPOCHS):
    grammar_model.train()
    attn_pool.train()
    classifier.train()
    train_losses = []

    for m, l, d, y in train_loader:
        m, l, d, y = m.to(DEVICE), l.to(DEVICE), d.to(DEVICE), y.to(DEVICE)

        emb          = grammar_model(m, l, d)
        grammar_feat = attn_pool(emb)

        dur_mean   = d.mean(dim=1, keepdim=True)
        dur_std    = d.std(dim=1,  keepdim=True)
        long_frac  = (d >= LONG_DUR_BUCKET).float().mean(dim=1, keepdim=True)
        short_frac = (d <= SHORT_DUR_BUCKET).float().mean(dim=1, keepdim=True)
        dur_feat   = torch.cat([dur_mean, dur_std, long_frac, short_frac], dim=1)

        features = torch.cat([grammar_feat, dur_feat], dim=1)
        logits   = classifier(features)
        loss     = F.cross_entropy(
            logits, y,
            weight=CLASS_WEIGHTS.to(DEVICE),
            label_smoothing=LABEL_SMOOTH,
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(grammar_model.parameters())
            + list(attn_pool.parameters())
            + list(classifier.parameters()),
            MAX_GRAD_NORM,
        )
        optimizer.step()
        train_losses.append(loss.item())

    # ── validation ──────────────────────────────────────────
    grammar_model.eval()
    attn_pool.eval()
    classifier.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for m, l, d, y in val_loader:
            m, l, d, y = m.to(DEVICE), l.to(DEVICE), d.to(DEVICE), y.to(DEVICE)
            emb          = grammar_model(m, l, d)
            grammar_feat = attn_pool(emb)
            dur_mean   = d.mean(dim=1, keepdim=True)
            dur_std    = d.std(dim=1,  keepdim=True)
            long_frac  = (d >= LONG_DUR_BUCKET).float().mean(dim=1, keepdim=True)
            short_frac = (d <= SHORT_DUR_BUCKET).float().mean(dim=1, keepdim=True)
            dur_feat   = torch.cat([dur_mean, dur_std, long_frac, short_frac], dim=1)
            features   = torch.cat([grammar_feat, dur_feat], dim=1)
            preds      = classifier(features).argmax(dim=-1)
            correct   += (preds == y).sum().item()
            total     += y.numel()

    val_acc   = correct / total
    mean_loss = float(np.mean(train_losses))
    cur_lrs   = scheduler.get_last_lr()
    history.append({
        "epoch": epoch, "train_loss": mean_loss, "val_acc": val_acc,
        "lr_encoder": cur_lrs[0], "lr_head": cur_lrs[1],
    })
    print(f"Epoch {epoch:02d} | Loss: {mean_loss:.4f} | Val acc: {val_acc:.3f} "
          f"| LR enc: {cur_lrs[0]:.2e}  head: {cur_lrs[1]:.2e}")

    scheduler.step()

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "encoder_state":    grammar_model.state_dict(),
            "attn_state":       attn_pool.state_dict(),
            "classifier_state": classifier.state_dict(),
            "val_acc":          best_val_acc,
            "epoch":            epoch,
            "num_states":       NUM_STATES,
            "class_names":      CLASS_NAMES,
        }, OUT_DIR / "best_model.pt")

# ============================================================
# TEST EVALUATION
# ============================================================
ckpt = torch.load(OUT_DIR / "best_model.pt", map_location=DEVICE, weights_only=False)
grammar_model.load_state_dict(ckpt["encoder_state"])
attn_pool.load_state_dict(ckpt["attn_state"])
classifier.load_state_dict(ckpt["classifier_state"])

grammar_model.eval()
attn_pool.eval()
classifier.eval()

all_preds  = []
all_labels = []

with torch.no_grad():
    for m, l, d, y in test_loader:
        m, l, d, y = m.to(DEVICE), l.to(DEVICE), d.to(DEVICE), y.to(DEVICE)
        emb          = grammar_model(m, l, d)
        grammar_feat = attn_pool(emb)
        dur_mean   = d.mean(dim=1, keepdim=True)
        dur_std    = d.std(dim=1,  keepdim=True)
        long_frac  = (d >= LONG_DUR_BUCKET).float().mean(dim=1, keepdim=True)
        short_frac = (d <= SHORT_DUR_BUCKET).float().mean(dim=1, keepdim=True)
        dur_feat   = torch.cat([dur_mean, dur_std, long_frac, short_frac], dim=1)
        features   = torch.cat([grammar_feat, dur_feat], dim=1)
        preds      = classifier(features).argmax(dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(y.cpu().tolist())

test_acc = (np.array(all_preds) == np.array(all_labels)).mean()
print(f"\nTest accuracy (fine-tuned, 5-class): {test_acc:.3f}")

# ============================================================
# PER-CLASS METRICS
# ============================================================
all_labels_np = np.array(all_labels)
all_preds_np  = np.array(all_preds)

cm = np.zeros((NUM_STATES, NUM_STATES), dtype=np.int64)
for t, p in zip(all_labels_np, all_preds_np):
    cm[t, p] += 1

precision_arr     = np.zeros(NUM_STATES)
recall_arr        = np.zeros(NUM_STATES)
f1_arr            = np.zeros(NUM_STATES)
per_class_metrics = {}

print(f"\n{'Class':<12}  {'Prec':>6}  {'Recall':>7}  {'F1':>6}  {'N':>7}")
print("-" * 48)
for c, name in enumerate(CLASS_NAMES):
    tp = int(cm[c, c])
    fp = int(cm[:, c].sum()) - tp
    fn = int(cm[c, :].sum()) - tp
    p  = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    r  = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r)  if (p  + r)  > 0 else 0.0
    precision_arr[c] = p
    recall_arr[c]    = r
    f1_arr[c]        = f1
    per_class_metrics[name] = {
        "precision": round(p,  4),
        "recall":    round(r,  4),
        "f1":        round(f1, 4),
        "n":         int(cm[c].sum()),
    }
    print(f"{name:<12}  {p:>6.3f}  {r:>7.3f}  {f1:>6.3f}  {int(cm[c].sum()):>7,}")

macro_f1 = float(f1_arr.mean())
print(f"\nMacro F1: {macro_f1:.3f}")

# ============================================================
# SAVE METRICS + HISTORY
# ============================================================
with open(OUT_DIR / "metrics.json", "w") as f:
    json.dump({
        "best_val_acc":     best_val_acc,
        "test_acc":         float(test_acc),
        "macro_f1":         macro_f1,
        "per_class":        per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "class_names":      CLASS_NAMES,
    }, f, indent=2)

with open(OUT_DIR / "training_history.json", "w") as f:
    json.dump(history, f, indent=2)

print("Saved metrics.json + training_history.json")

# ============================================================
# PLOT 1 — Training curves
# ============================================================
epochs_plot = [h["epoch"]      for h in history]
loss_plot   = [h["train_loss"] for h in history]
acc_plot    = [h["val_acc"]    for h in history]
lr_enc_plot = [h["lr_encoder"] for h in history]
lr_hd_plot  = [h["lr_head"]   for h in history]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.5, 2.2))

ax1.plot(epochs_plot, loss_plot, color="#0072B2")
ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-entropy loss")
ax1.set_title("Training loss (fine-tuned grammar, 5-class)")
for s in ["top", "right"]: ax1.spines[s].set_visible(False)

ax2.plot(epochs_plot, acc_plot, color="#E69F00")
ax2.axhline(1 / NUM_STATES, color="gray", linestyle="--", linewidth=0.7,
            label=f"Chance ({1/NUM_STATES:.2f})")
ax2.set_xlabel("Epoch"); ax2.set_ylabel("Validation accuracy")
ax2.set_title("Validation accuracy"); ax2.set_ylim(0, 1)
ax2.legend(fontsize=5, frameon=False)
for s in ["top", "right"]: ax2.spines[s].set_visible(False)

ax3.plot(epochs_plot, lr_enc_plot, color="#0072B2", label="Encoder")
ax3.plot(epochs_plot, lr_hd_plot,  color="#E69F00", label="Head")
ax3.set_xlabel("Epoch"); ax3.set_ylabel("Learning rate")
ax3.set_title("LR schedule (warmup + cosine)")
ax3.legend(fontsize=5, frameon=False)
for s in ["top", "right"]: ax3.spines[s].set_visible(False)

plt.tight_layout()
plt.savefig(OUT_DIR / "training_curves.pdf")
plt.close()
print("Saved training_curves.pdf")

# ============================================================
# PLOT 2 — Normalised confusion matrix  (display order)
# ============================================================
cm_plot = cm[np.ix_(DISPLAY_IDX, DISPLAY_IDX)]
cm_norm = cm_plot.astype(float) / cm_plot.sum(axis=1, keepdims=True)

cmap = plt.cm.Blues
norm = plt.Normalize(vmin=0, vmax=1)

fig, ax = plt.subplots(figsize=(3.8, 3.2))
for i in range(NUM_STATES):
    for j in range(NUM_STATES):
        val = cm_norm[i, j]
        ax.add_patch(plt.Rectangle(
            (j - 0.5, i - 0.5), 1, 1,
            facecolor=cmap(norm(val)), edgecolor="white", linewidth=0.5,
        ))
        color = "white" if val > 0.6 else "black"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=5, color=color)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, label="Recall")
ax.set_xlim(-0.5, NUM_STATES - 0.5)
ax.set_ylim(NUM_STATES - 0.5, -0.5)
ax.set_xticks(range(NUM_STATES)); ax.set_xticklabels(DISPLAY_NAMES, rotation=30, ha="right")
ax.set_yticks(range(NUM_STATES)); ax.set_yticklabels(DISPLAY_NAMES)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("Fine-tuned grammar — 5-class confusion matrix")

plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.pdf")
plt.close()
print("Saved confusion_matrix.pdf")

# ============================================================
# PLOT 3 — Per-class metrics bar chart
# ============================================================
x      = np.arange(NUM_STATES)
width  = 0.22
colors = ["#0072B2", "#E69F00", "#009E73"]

fig, ax = plt.subplots(figsize=(4.5, 2.5))
ax.bar(x - width, precision_arr, width, label="Precision", color=colors[0], edgecolor="none")
ax.bar(x,         recall_arr,    width, label="Recall",    color=colors[1], edgecolor="none")
ax.bar(x + width, f1_arr,        width, label="F1",        color=colors[2], edgecolor="none")
ax.axhline(macro_f1, color="black", linestyle="--", linewidth=0.8,
           label=f"Macro F1 = {macro_f1:.3f}", zorder=5)
ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
ax.set_ylim(0, 1.1); ax.set_ylabel("Score")
ax.set_title("Per-class metrics — fine-tuned grammar (5-class)")
ax.legend(fontsize=5, frameon=False)
for s in ["top", "right"]: ax.spines[s].set_visible(False)

plt.tight_layout()
plt.savefig(OUT_DIR / "per_class_metrics.pdf")
plt.close()
print("Saved per_class_metrics.pdf")

print(f"\n✅  Fine-tuned grammar classifier (5-class) complete")
print(f"Saved to: {OUT_DIR.resolve()}")
