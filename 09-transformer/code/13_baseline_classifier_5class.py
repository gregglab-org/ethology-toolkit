#!/usr/bin/env python3
"""
Script 15 — Baseline classifier (5-class, all metabolic states)

Same architecture as script 03 (motif embedding → mean pooling → MLP),
but trained on all 5 original states with no filtering.

Classes (from state_map.json):
  0 = 24hr fast
  1 = 72hr fast
  2 = 72hr fast + 12hr refeed
  3 = 72hr fast + 1 week refeed
  4 = Fed
  (integer IDs assigned by script 01 — verified from state_map.json at runtime)

Outputs:
  training_outputs/baseline_classifier_5class/best_model.pt
  training_outputs/baseline_classifier_5class/metrics.json
  training_outputs/baseline_classifier_5class/training_history.json
  training_outputs/baseline_classifier_5class/training_curves.pdf
  training_outputs/baseline_classifier_5class/confusion_matrix.pdf
"""

import json
import random
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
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
DATA_DIR       = Path("data/splits")
STATE_MAP_PATH = Path("data/segment_windows/state_map.json")
OUT_DIR        = Path("training_outputs/baseline_classifier_5class")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 512
EPOCHS     = 20
LR         = 3e-4
SEED       = 1234

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ============================================================
# LOAD STATE MAP  — derive class names and short labels
# ============================================================
with open(STATE_MAP_PATH) as f:
    STATE_MAP = json.load(f)

# state_map.json: {state_name: integer_id}
id_to_state = {v: k for k, v in STATE_MAP.items()}
NUM_STATES  = len(STATE_MAP)

# Short labels for plots (keep axes readable)
SHORT_LABELS = {
    "Fed":                          "FED",
    "24hr fast":                    "24h FAST",
    "72hr fast":                    "72h FAST",
    "72hr fast + 12hr refeed":      "12h REFED",
    "72hr fast + 1 week refeed":    "1wk REFED",
}

CLASS_NAMES = [SHORT_LABELS.get(id_to_state[i], id_to_state[i]) for i in range(NUM_STATES)]
print(f"Classes: {CLASS_NAMES}")

# ============================================================
# LOAD SPLITS  (no filtering — all 5 states kept)
# ============================================================
def load_npz(path):
    return np.load(path, allow_pickle=True)["data"]

train_windows = load_npz(DATA_DIR / "train.npz")
val_windows   = load_npz(DATA_DIR / "val.npz")
test_windows  = load_npz(DATA_DIR / "test.npz")

print(f"Train windows: {len(train_windows):,}")
print(f"Val windows:   {len(val_windows):,}")
print(f"Test windows:  {len(test_windows):,}")

train_dist = Counter(int(w["y_state"]) for w in train_windows)
print("Train class distribution:", {CLASS_NAMES[k]: v for k, v in sorted(train_dist.items())})

NUM_MOTIFS  = int(max(w["X_motif"].max() for w in train_windows) + 1)
WINDOW_SIZE = train_windows[0]["X_motif"].shape[0]
print(f"Motifs: {NUM_MOTIFS}  |  Window: {WINDOW_SIZE}  |  States: {NUM_STATES}")

# Validate motif IDs in val/test
for split_name, split_windows in [("val", val_windows), ("test", test_windows)]:
    max_motif = max(w["X_motif"].max() for w in split_windows)
    if max_motif >= NUM_MOTIFS:
        raise ValueError(
            f"{split_name} contains motif id {max_motif} "
            f"but embedding only covers 0–{NUM_MOTIFS - 1}"
        )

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
            torch.tensor(w["X_motif"], dtype=torch.long),
            torch.tensor(int(w["y_state"]), dtype=torch.long),
        )

train_loader = DataLoader(WindowDataset(train_windows), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(WindowDataset(val_windows),   batch_size=BATCH_SIZE)
test_loader  = DataLoader(WindowDataset(test_windows),  batch_size=BATCH_SIZE)

# ============================================================
# MODEL  — identical to script 03
# ============================================================
class BaselineClassifier(nn.Module):
    def __init__(self, num_motifs, emb_dim=64, num_states=5):
        super().__init__()
        self.embed = nn.Embedding(num_motifs, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_states),
        )

    def forward(self, x):
        emb    = self.embed(x)       # (B, T, D)
        pooled = emb.mean(dim=1)     # (B, D)
        return self.mlp(pooled)

model = BaselineClassifier(num_motifs=NUM_MOTIFS, num_states=NUM_STATES).to(DEVICE)
opt   = torch.optim.AdamW(model.parameters(), lr=LR)

# ============================================================
# TRAINING
# ============================================================
best_val_acc = 0.0
history      = []

for epoch in range(EPOCHS):
    model.train()
    losses = []

    for x, y in train_loader:
        x, y   = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss   = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y  = x.to(DEVICE), y.to(DEVICE)
            preds = model(x).argmax(dim=-1)
            correct += (preds == y).sum().item()
            total   += y.numel()

    val_acc   = correct / total
    mean_loss = float(np.mean(losses))
    history.append({"epoch": epoch, "train_loss": mean_loss, "val_acc": val_acc})
    print(f"Epoch {epoch:02d} | Train loss: {mean_loss:.4f} | Val acc: {val_acc:.3f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(
            {"model_state": model.state_dict(), "epoch": epoch, "val_acc": val_acc},
            OUT_DIR / "best_model.pt",
        )

# ============================================================
# TEST EVALUATION
# ============================================================
model.load_state_dict(
    torch.load(OUT_DIR / "best_model.pt", map_location=DEVICE, weights_only=False)["model_state"]
)
model.eval()

all_preds  = []
all_labels = []
correct, total = 0, 0

with torch.no_grad():
    for x, y in test_loader:
        x, y  = x.to(DEVICE), y.to(DEVICE)
        preds = model(x).argmax(dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(y.cpu().tolist())
        correct += (preds == y).sum().item()
        total   += y.numel()

test_acc = correct / total
print(f"\nTest accuracy (5-class): {test_acc:.3f}")

# Per-class metrics
all_labels_np = np.array(all_labels)
all_preds_np  = np.array(all_preds)

cm = np.zeros((NUM_STATES, NUM_STATES), dtype=int)
for t, p in zip(all_labels_np, all_preds_np):
    cm[t, p] += 1

per_class_metrics = {}
print(f"\n{'Class':<12}  {'Prec':>6}  {'Recall':>7}  {'F1':>6}  {'N':>7}")
print("-" * 45)
for c, name in enumerate(CLASS_NAMES):
    tp = cm[c, c]
    fp = int(cm[:, c].sum()) - tp
    fn = int(cm[c, :].sum()) - tp
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall    = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    per_class_metrics[name] = {
        "precision": round(precision, 4),
        "recall":    round(recall, 4),
        "f1":        round(f1, 4),
        "n":         int(cm[c].sum()),
    }
    print(f"{name:<12}  {precision:>6.3f}  {recall:>7.3f}  {f1:>6.3f}  {int(cm[c].sum()):>7,}")

# ============================================================
# SAVE METRICS
# ============================================================
with open(OUT_DIR / "metrics.json", "w") as f:
    json.dump({
        "best_val_acc":     best_val_acc,
        "test_acc":         test_acc,
        "per_class":        per_class_metrics,
        "confusion_matrix": cm.tolist(),
    }, f, indent=2)

with open(OUT_DIR / "training_history.json", "w") as f:
    json.dump(history, f, indent=2)

# ============================================================
# PLOT 1 — Training curves
# ============================================================
epochs_plot       = [h["epoch"]      for h in history]
train_losses_plot = [h["train_loss"] for h in history]
val_accs_plot     = [h["val_acc"]    for h in history]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.2))

ax1.plot(epochs_plot, train_losses_plot, color="#0072B2")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Cross-entropy loss")
ax1.set_title("Training loss (Baseline classifier, 5-class)")
for spine in ["top", "right"]:
    ax1.spines[spine].set_visible(False)

ax2.plot(epochs_plot, val_accs_plot, color="#E69F00")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Validation accuracy")
ax2.set_title("Validation accuracy")
ax2.set_ylim(0, 1)
for spine in ["top", "right"]:
    ax2.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig(OUT_DIR / "training_curves.pdf")
plt.close()

# ============================================================
# PLOT 2 — Normalised confusion matrix
# ============================================================
# Reorder rows/cols: Fed → 24h fast → 72h fast → 12h refeed → 1wk refeed
_DISPLAY_ORDER = [
    "Fed", "24hr fast", "72hr fast",
    "72hr fast + 12hr refeed", "72hr fast + 1 week refeed",
]
display_idx   = [STATE_MAP[name] for name in _DISPLAY_ORDER]
DISPLAY_NAMES = [SHORT_LABELS[name] for name in _DISPLAY_ORDER]
cm_plot       = cm[np.ix_(display_idx, display_idx)]

cm_norm = cm_plot.astype(float) / cm_plot.sum(axis=1, keepdims=True)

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
ax.set_xticklabels(DISPLAY_NAMES, rotation=30, ha="right")
ax.set_yticklabels(DISPLAY_NAMES)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Baseline classifier — 5-class confusion matrix")

plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.pdf")
plt.close()

print(f"\n✅ Baseline classifier (5-class) complete")
print(f"Saved to: {OUT_DIR.resolve()}")
