#!/usr/bin/env python3
"""
Script 16 — Logistic Regression baseline (5-class, all metabolic states)

Same approach as script 04 but trained on all 5 original states with no filtering.

Features per window:
- Normalized motif histogram  (NUM_MOTIFS dims)
- Mean duration bucket index
- Std duration bucket index
- Fraction of long segments   (bucket >= 7, raw duration > 64 frames)
- Fraction of short segments  (bucket <= 1, raw duration <= 2 frames)

Classes (from state_map.json):
  IDs assigned by script 01 — verified from state_map.json at runtime

Outputs:
  training_outputs/logistic_regression_5class/model.pkl
  training_outputs/logistic_regression_5class/metrics.json
  training_outputs/logistic_regression_5class/confusion_matrix.pdf
  training_outputs/logistic_regression_5class/per_class_metrics.pdf
  training_outputs/logistic_regression_5class/motif_coefficients.pdf
"""

import json
from pathlib import Path

import numpy as np
import joblib
import matplotlib
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    classification_report,
    precision_recall_fscore_support,
)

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
SPLIT_DIR      = Path("data/splits")
STATE_MAP_PATH = Path("data/segment_windows/state_map.json")
OUT_DIR        = Path("training_outputs/logistic_regression_5class")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 1234

# Duration bucket thresholds — X_duration holds bucket *indices*, not raw frame counts.
# DURATION_BINS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
# bucket index >= 7  →  raw duration > 64 frames
# bucket index <= 1  →  raw duration ≤ 2 frames (approx < 4)
LONG_DUR_BUCKET  = 7
SHORT_DUR_BUCKET = 1

# ============================================================
# LOAD STATE MAP  — derive class names
# ============================================================
with open(STATE_MAP_PATH) as f:
    STATE_MAP = json.load(f)

id_to_state = {v: k for k, v in STATE_MAP.items()}
NUM_STATES  = len(STATE_MAP)

SHORT_LABELS = {
    "Fed":                       "FED",
    "24hr fast":                 "24h FAST",
    "72hr fast":                 "72h FAST",
    "72hr fast + 12hr refeed":   "12h REFED",
    "72hr fast + 1 week refeed": "1wk REFED",
}
CLASS_NAMES = [SHORT_LABELS.get(id_to_state[i], id_to_state[i]) for i in range(NUM_STATES)]
print(f"Classes: {CLASS_NAMES}")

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

NUM_MOTIFS = int(max(w["X_motif"].max() for w in train_data) + 1)
print(f"Feature dim: motif histogram ({NUM_MOTIFS}) + duration (4) = {NUM_MOTIFS + 4}")

# ============================================================
# FEATURE EXTRACTION
# ============================================================
def window_to_features(w):
    motifs = np.asarray(w["X_motif"], dtype=np.int64)
    durs   = np.asarray(w["X_duration"], dtype=np.float32)

    hist = np.bincount(motifs, minlength=NUM_MOTIFS).astype(np.float32)
    hist /= hist.sum() + 1e-9

    dur_mean   = durs.mean()
    dur_std    = durs.std()
    long_frac  = (durs >= LONG_DUR_BUCKET).mean()
    short_frac = (durs <= SHORT_DUR_BUCKET).mean()

    return np.concatenate([hist, [dur_mean, dur_std, long_frac, short_frac]])


def build_arrays(windows):
    X, y = [], []
    for w in windows:
        X.append(window_to_features(w))
        y.append(int(w["y_state"]))
    return np.stack(X), np.array(y, dtype=np.int64)


print("Building feature arrays...")
X_train, y_train = build_arrays(train_data)
X_val,   y_val   = build_arrays(val_data)
X_test,  y_test  = build_arrays(test_data)

# ============================================================
# TRAIN
# ============================================================
print("\nFitting Logistic Regression (L2, multinomial)...")
clf = LogisticRegression(
    C=1.0,
    max_iter=1000,
    solver="lbfgs",
    multi_class="multinomial",
    random_state=SEED,
    n_jobs=-1,
)
clf.fit(X_train, y_train)

# ============================================================
# EVALUATE
# ============================================================
val_preds  = clf.predict(X_val)
test_preds = clf.predict(X_test)

val_acc          = accuracy_score(y_val,  val_preds)
test_acc         = accuracy_score(y_test, test_preds)
test_bacc        = balanced_accuracy_score(y_test, test_preds)
test_macro_f1    = f1_score(y_test, test_preds, average="macro")
test_weighted_f1 = f1_score(y_test, test_preds, average="weighted")

print(f"\nVal accuracy:        {val_acc:.3f}")
print(f"Test accuracy:       {test_acc:.3f}")
print(f"Test balanced acc:   {test_bacc:.3f}")
print(f"Test macro F1:       {test_macro_f1:.3f}")
print(f"Test weighted F1:    {test_weighted_f1:.3f}")
print(f"\n{classification_report(y_test, test_preds, target_names=CLASS_NAMES)}")

# ============================================================
# SAVE
# ============================================================
joblib.dump(clf, OUT_DIR / "model.pkl")

precision, recall, f1, support = precision_recall_fscore_support(
    y_test, test_preds, labels=list(range(NUM_STATES))
)
per_class_metrics = {
    CLASS_NAMES[c]: {
        "precision": round(float(precision[c]), 4),
        "recall":    round(float(recall[c]),    4),
        "f1":        round(float(f1[c]),        4),
        "n":         int(support[c]),
    }
    for c in range(NUM_STATES)
}

cm = confusion_matrix(y_test, test_preds, labels=list(range(NUM_STATES)))

with open(OUT_DIR / "metrics.json", "w") as f:
    json.dump(
        {
            "val_acc":           float(val_acc),
            "test_acc":          float(test_acc),
            "balanced_accuracy": float(test_bacc),
            "macro_f1":          float(test_macro_f1),
            "weighted_f1":       float(test_weighted_f1),
            "per_class":         per_class_metrics,
            "confusion_matrix":  cm.tolist(),
        },
        f,
        indent=2,
    )

# ============================================================
# PLOT 1 — Normalised confusion matrix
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
ax.set_title("Logistic regression — 5-class confusion matrix")

plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.pdf")
plt.close()

# ============================================================
# PLOT 2 — Per-class precision / recall / F1
# ============================================================
x      = np.arange(NUM_STATES)
width  = 0.25
colors = ["#0072B2", "#E69F00", "#009E73"]

fig, ax = plt.subplots(figsize=(4.5, 2.2))
ax.bar(x - width, precision, width, label="Precision", color=colors[0])
ax.bar(x,         recall,    width, label="Recall",    color=colors[1])
ax.bar(x + width, f1,        width, label="F1",        color=colors[2])
ax.set_xticks(x)
ax.set_xticklabels(CLASS_NAMES, rotation=15, ha="right")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("Per-class metrics — logistic regression (5-class)")
ax.legend(fontsize=5, frameon=False)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig(OUT_DIR / "per_class_metrics.pdf")
plt.close()

# ============================================================
# PLOT 3 — Top motif coefficients per class
# ============================================================
TOP_N      = 10
coef       = clf.coef_             # shape: (NUM_STATES, NUM_MOTIFS + 4)
motif_coef = coef[:, :NUM_MOTIFS]  # drop duration features

fig, axes = plt.subplots(1, NUM_STATES, figsize=(8.5, 2.2), sharey=False)
for c, (ax, name) in enumerate(zip(axes, CLASS_NAMES)):
    vals     = motif_coef[c]
    top_idx  = np.argsort(np.abs(vals))[-TOP_N:][::-1]
    top_vals = vals[top_idx]
    bar_colors = ["#0072B2" if v > 0 else "#D55E00" for v in top_vals]
    ax.barh(range(TOP_N), top_vals[::-1], color=bar_colors[::-1])
    ax.set_yticks(range(TOP_N))
    ax.set_yticklabels([f"m{i}" for i in top_idx[::-1]], fontsize=4)
    ax.set_xlabel("Coefficient")
    ax.set_title(name, fontsize=6)
    ax.axvline(0, color="black", linewidth=0.5)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

fig.suptitle("Top motif coefficients per class", fontsize=7)
plt.tight_layout()
plt.savefig(OUT_DIR / "motif_coefficients.pdf")
plt.close()

print(f"\n✅ Logistic regression (5-class) complete")
print(f"Saved to: {OUT_DIR.resolve()}")
print("Plots: confusion_matrix.pdf  per_class_metrics.pdf  motif_coefficients.pdf")
