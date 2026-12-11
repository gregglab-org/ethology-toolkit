#!/usr/bin/env python3
"""
Script 17 — Fine-tuned grammar transformer classifier (3-class)

Identical architecture and inputs to scripts 07 and 11, but the pretrained
encoder is fine-tuned end-to-end using differential learning rates rather
than being frozen.

  Encoder (pretrained):        LR = 1e-5  — slow updates preserve learned grammar
  Attention pool + classifier: LR = 3e-4  — same as scripts 07 and 11

Ablation ladder (single variable: what happens to the pretrained encoder):
  Script 11: randomly initialised encoder, full LR end-to-end (no pretraining)
  Script 07: pretrained encoder, FROZEN   (pretraining, no fine-tuning)
  Script 17: pretrained encoder, fine-tuned (pretraining + fine-tuning)  ← this script

3-class classification:
  0 = FED
  1 = FASTED  (72hr fast only)
  2 = REFED   (72hr fast + 1 week refeed)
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
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6,
    "axes.titlesize": 7,
    "axes.labelsize": 6,
    "xtick.labelsize": 5,
    "ytick.labelsize": 5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.5,
    "axes.edgecolor": "black",
    "lines.linewidth": 1.0,
    "axes.grid": False,
})

# ============================================================
# CONFIG
# ============================================================
SPLIT_DIR         = Path("data/splits")
STATE_MAP_PATH    = Path("data/segment_windows/state_map.json")
GRAMMAR_MODEL_DIR = Path("training_outputs/segment_model")
OUT_DIR           = Path("training_outputs/finetuned_classifier")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE   = 128
EPOCHS       = 40
LR_ENCODER   = 3e-5   # 3× larger than v1 — encoder needs to actually adapt
LR_HEAD      = 3e-4   # same as scripts 07 and 11
WEIGHT_DECAY = 1e-2   # explicit L2; reduces head memorisation
MAX_GRAD_NORM = 1.0   # gradient clipping — stabilises larger encoder LR
LABEL_SMOOTH  = 0.1   # prevents loss collapsing to zero / overconfident predictions
SEED         = 1234

# Duration bucket thresholds — X_duration holds bucket *indices*, not raw frame counts.
# DURATION_BINS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
# bucket index >= 7  →  raw duration > 64 frames
# bucket index <= 1  →  raw duration ≤ 2 frames
LONG_DUR_BUCKET  = 7
SHORT_DUR_BUCKET = 1

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

random.seed(SEED)
torch.manual_seed(SEED)
np.random.seed(SEED)

# ============================================================
# LOAD DATA
# ============================================================
def load_npz(path):
    return np.load(path, allow_pickle=True)["data"]

train_data = load_npz(SPLIT_DIR / "train.npz")
val_data   = load_npz(SPLIT_DIR / "val.npz")
test_data  = load_npz(SPLIT_DIR / "test.npz")

print(f"Train windows: {len(train_data):,}")
print(f"Val windows:   {len(val_data):,}")
print(f"Test windows:  {len(test_data):,}")

# ============================================================
# 3-CLASS REMAP + FILTER
# ============================================================
with open(STATE_MAP_PATH) as f:
    STATE_MAP = json.load(f)

id_to_state = {v: k for k, v in STATE_MAP.items()}


def map_to_3class(original_id):
    """Return 0/1/2 or None to exclude the window from the 3-class task.

    Included:  Fed → 0,  72hr fast → 1,  72hr fast + 1 week refeed → 2
    Excluded (return None): 24hr fast, 72hr fast + 12hr refeed
    """
    state_name = id_to_state[int(original_id)]
    if state_name == "Fed":
        return 0
    elif state_name == "72hr fast":
        return 1
    elif state_name == "72hr fast + 1 week refeed":
        return 2
    else:
        return None  # exclude: 24hr fast, 72hr fast + 12hr refeed


def filter_and_remap(windows):
    result = []
    for w in windows:
        label = map_to_3class(w["y_state"])
        if label is not None:
            w["y_state"] = label
            result.append(w)
    return result


train_data = filter_and_remap(train_data)
val_data   = filter_and_remap(val_data)
test_data  = filter_and_remap(test_data)
print(f"After filtering — train: {len(train_data):,}  val: {len(val_data):,}  test: {len(test_data):,}")

CLASS_NAMES = ["FED", "FASTED", "REFED"]
NUM_STATES  = 3
train_dist  = Counter(int(w["y_state"]) for w in train_data)
print("Train class distribution:", {CLASS_NAMES[k]: v for k, v in sorted(train_dist.items())})

# Inverse-frequency class weights: upweights minority classes (FASTED, REFED)
# relative to the majority class (FED), shifting the decision boundary away
# from the FED basin where most errors accumulate.
_counts = np.array([train_dist[c] for c in range(NUM_STATES)], dtype=np.float32)
_weights = len(train_data) / (NUM_STATES * _counts)   # shape: (3,)
CLASS_WEIGHTS = torch.tensor(_weights, dtype=torch.float32)
print("Class weights:", {CLASS_NAMES[i]: f"{CLASS_WEIGHTS[i]:.3f}" for i in range(NUM_STATES)})

# ============================================================
# DATASET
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
            torch.tensor(w["y_state"],    dtype=torch.long),
        )


train_loader = DataLoader(WindowDataset(train_data), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(WindowDataset(val_data),   batch_size=BATCH_SIZE)
test_loader  = DataLoader(WindowDataset(test_data),  batch_size=BATCH_SIZE)

# ============================================================
# LOAD PRETRAINED GRAMMAR MODEL  (weights kept, gradients enabled)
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

print(f"Architecture: D_MODEL={D_MODEL}, N_HEADS={N_HEADS}, N_LAYERS={N_LAYERS}")


class GrammarTransformer(nn.Module):
    """Identical to script 07. Weights loaded from pretraining; NOT frozen."""
    def __init__(self):
        super().__init__()
        self.motif_emb = nn.Embedding(NUM_MOTIFS, D_MODEL)
        self.loc_emb   = nn.Embedding(NUM_LOC,    D_MODEL)
        self.dur_emb   = nn.Embedding(NUM_DUR,    D_MODEL)
        self.pos = nn.Parameter(torch.zeros(1, WINDOW, D_MODEL))

        enc = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=N_HEADS,
            dim_feedforward=FF_DIM,
            batch_first=True,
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


grammar_model = GrammarTransformer().to(DEVICE)
grammar_model.load_state_dict(grammar_ckpt["model_state"], strict=False)
# NOTE: no requires_grad = False here — encoder is fine-tuned, not frozen

# ============================================================
# ATTENTION POOLING + CLASSIFIER  (identical to scripts 07 and 11)
# ============================================================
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


attn_pool  = AttentionPooling(D_MODEL).to(DEVICE)
classifier = GrammarClassifier().to(DEVICE)

# Differential learning rates: slow for encoder, normal for head
optimizer = torch.optim.AdamW([
    {"params": grammar_model.parameters(),                                   "lr": LR_ENCODER, "weight_decay": WEIGHT_DECAY},
    {"params": list(attn_pool.parameters()) + list(classifier.parameters()), "lr": LR_HEAD,    "weight_decay": WEIGHT_DECAY},
])

# 3-epoch linear warmup → cosine annealing to eta_min
# Warmup prevents the large initial LR from destabilising pretrained weights.
WARMUP_EPOCHS = 3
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
    grammar_model.train()   # encoder updates during training
    attn_pool.train()
    classifier.train()
    train_losses = []

    for m, l, d, y in train_loader:
        m, l, d, y = m.to(DEVICE), l.to(DEVICE), d.to(DEVICE), y.to(DEVICE)

        # encoder is NOT wrapped in torch.no_grad() — gradients flow through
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

    # ---- validation ----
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

            features = torch.cat([grammar_feat, dur_feat], dim=1)
            preds    = classifier(features).argmax(dim=-1)
            correct += (preds == y).sum().item()
            total   += y.numel()

    val_acc   = correct / total
    mean_loss = float(np.mean(train_losses))
    cur_lr_enc  = scheduler.get_last_lr()[0]
    cur_lr_head = scheduler.get_last_lr()[1]
    history.append({
        "epoch": epoch, "train_loss": mean_loss, "val_acc": val_acc,
        "lr_encoder": cur_lr_enc, "lr_head": cur_lr_head,
    })
    print(f"Epoch {epoch:02d} | Loss: {mean_loss:.4f} | Val acc: {val_acc:.3f} "
          f"| LR enc: {cur_lr_enc:.2e}  head: {cur_lr_head:.2e}")

    scheduler.step()

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(
            {
                "encoder_state":    grammar_model.state_dict(),
                "attn_state":       attn_pool.state_dict(),
                "classifier_state": classifier.state_dict(),
                "val_acc":          best_val_acc,
                "epoch":            epoch,
            },
            OUT_DIR / "best_model.pt",
        )

# ============================================================
# TEST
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

        features = torch.cat([grammar_feat, dur_feat], dim=1)
        preds    = classifier(features).argmax(dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(y.cpu().tolist())

test_acc = (np.array(all_preds) == np.array(all_labels)).mean()
print(f"\nTest accuracy (fine-tuned, 3-class): {test_acc:.3f}")

# ============================================================
# PER-CLASS METRICS
# ============================================================
all_labels_np = np.array(all_labels)
all_preds_np  = np.array(all_preds)

cm = np.zeros((NUM_STATES, NUM_STATES), dtype=np.int64)
for t, p in zip(all_labels_np, all_preds_np):
    cm[t, p] += 1

print("\nConfusion matrix (rows=true, cols=predicted):")
print(f"{'':>8}" + "".join(f"  {n:>7}" for n in CLASS_NAMES))
for i, name in enumerate(CLASS_NAMES):
    print(f"{name:>8}" + "".join(f"  {cm[i,j]:>7,}" for j in range(NUM_STATES)))

precision_arr = np.zeros(NUM_STATES)
recall_arr    = np.zeros(NUM_STATES)
f1_arr        = np.zeros(NUM_STATES)
per_class_metrics = {}

print(f"\n{'Class':>8}  {'Prec':>6}  {'Recall':>7}  {'F1':>6}  {'N':>7}")
for c, name in enumerate(CLASS_NAMES):
    tp = cm[c, c]
    fp = int(cm[:, c].sum()) - tp
    fn = int(cm[c, :].sum()) - tp
    p  = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    r  = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    precision_arr[c] = p
    recall_arr[c]    = r
    f1_arr[c]        = f1
    per_class_metrics[name] = {
        "precision": round(p,  4),
        "recall":    round(r,  4),
        "f1":        round(f1, 4),
        "n":         int(cm[c].sum()),
    }
    print(f"{name:>8}  {p:>6.3f}  {r:>7.3f}  {f1:>6.3f}  {int(cm[c].sum()):>7,}")

macro_f1 = float(f1_arr.mean())
print(f"\nMacro F1: {macro_f1:.3f}")

# ============================================================
# SAVE METRICS + HISTORY
# ============================================================
with open(OUT_DIR / "metrics.json", "w") as f:
    json.dump(
        {
            "best_val_acc":     best_val_acc,
            "test_acc":         float(test_acc),
            "macro_f1":         macro_f1,
            "per_class":        per_class_metrics,
            "confusion_matrix": cm.tolist(),
        },
        f,
        indent=2,
    )

with open(OUT_DIR / "training_history.json", "w") as f:
    json.dump(history, f, indent=2)

# ============================================================
# TRAINING CURVE PLOT
# ============================================================
epochs_plot       = [h["epoch"]      for h in history]
train_losses_plot = [h["train_loss"] for h in history]
val_accs_plot     = [h["val_acc"]    for h in history]
lr_enc_plot       = [h["lr_encoder"] for h in history]
lr_head_plot      = [h["lr_head"]    for h in history]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.5, 2.2))

ax1.plot(epochs_plot, train_losses_plot, color="#0072B2")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Cross-entropy loss")
ax1.set_title("Training loss (fine-tuned grammar)")
for spine in ["top", "right"]:
    ax1.spines[spine].set_visible(False)

ax2.plot(epochs_plot, val_accs_plot, color="#E69F00")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Validation accuracy")
ax2.set_title("Validation accuracy")
ax2.set_ylim(0, 1)
for spine in ["top", "right"]:
    ax2.spines[spine].set_visible(False)

ax3.plot(epochs_plot, lr_enc_plot,  color="#0072B2", label="Encoder")
ax3.plot(epochs_plot, lr_head_plot, color="#E69F00", label="Head")
ax3.set_xlabel("Epoch")
ax3.set_ylabel("Learning rate")
ax3.set_title("LR schedule (cosine)")
ax3.legend(fontsize=5, frameon=False)
for spine in ["top", "right"]:
    ax3.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig(OUT_DIR / "training_curves.pdf")
plt.close()

# ============================================================
# CONFUSION MATRIX PLOT
# ============================================================
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

cmap = plt.cm.Blues
norm = plt.Normalize(vmin=0, vmax=1)

fig, ax = plt.subplots(figsize=(3.6, 3.0))
for i in range(NUM_STATES):
    for j in range(NUM_STATES):
        val = cm_norm[i, j]
        ax.add_patch(plt.Rectangle(
            (j - 0.5, i - 0.5), 1, 1,
            facecolor=cmap(norm(val)),
            edgecolor="white",
            linewidth=0.5,
        ))
        color = "white" if val > 0.6 else "black"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=5, color=color)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04, label="Recall")

ax.set_xlim(-0.5, NUM_STATES - 0.5)
ax.set_ylim(NUM_STATES - 0.5, -0.5)
ax.set_xticks(range(NUM_STATES))
ax.set_yticks(range(NUM_STATES))
ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
ax.set_yticklabels(CLASS_NAMES)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Fine-tuned grammar — 3-class confusion matrix")

plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.pdf")
plt.close()

# ============================================================
# PER-CLASS METRICS BAR CHART
# ============================================================
x      = np.arange(NUM_STATES)
width  = 0.25
colors = ["#0072B2", "#E69F00", "#009E73"]

fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.bar(x - width, precision_arr, width, label="Precision", color=colors[0])
ax.bar(x,         recall_arr,    width, label="Recall",    color=colors[1])
ax.bar(x + width, f1_arr,        width, label="F1",        color=colors[2])

ax.axhline(macro_f1, color="black", linestyle="--", linewidth=0.8,
           label=f"Macro F1 = {macro_f1:.3f}", zorder=5)

ax.set_xticks(x)
ax.set_xticklabels(CLASS_NAMES, rotation=15, ha="right")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("Per-class metrics — fine-tuned grammar (3-class)")
ax.legend(fontsize=5, frameon=False)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig(OUT_DIR / "per_class_metrics.pdf")
plt.close()

print(f"\n✅ Fine-tuned grammar classifier complete")
print(f"Saved to: {OUT_DIR.resolve()}")
