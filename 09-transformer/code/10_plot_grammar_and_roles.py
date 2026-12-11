#!/usr/bin/env python3
"""
Grammar graphs and biological roles for the segment-level behavior model.

Produces:
1. Grammar graphs  — data (blue), model (red), overlay (purple / blue / red)
2. Grammar validation — Precision / Recall / F1 bar + Spearman ρ scatter
3. Biological roles — in-degree vs out-degree scatter, coloured by mean
                      duration, outlined by role (Hub / Sink / Source / Relay)
4. Teacher-forced top-3 stripes — colour-coded ground-truth & prediction strip
5. Duration-conditioned grammar — short / medium / long edge graphs
"""

import json
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

try:
    import networkx as nx
    HAS_NX = True
except ImportError:
    HAS_NX = False
    print("networkx not found — grammar graph panels will be skipped")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
SEGMENT_DIR  = Path("data/segment_sequences")
MODEL_DIR    = Path("training_outputs/segment_model")
OUT_DIR      = Path("figures/grammar_analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT   = MODEL_DIR / "best_model.pt"
SPLITS_FILE  = MODEL_DIR / "splits.json"

DEVICE = (
    "cuda"  if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

CONTEXT         = 64      # transformer context window for grammar extraction
TOPK_MODEL      = 3       # top-k predictions used to build model grammar
MIN_DATA_PROB   = 0.005   # edge probability threshold for data grammar graph
MIN_MODEL_PROB  = 0.005   # edge probability threshold for model grammar graph
STRIPE_LEN      = 300     # number of time-steps in teacher-forced strip
STRIPE_SESSION  = 0       # which test session to use for the strip

DURATION_BINS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def bucket_duration(d):
    for i, b in enumerate(DURATION_BINS):
        if d <= b:
            return i
    return len(DURATION_BINS)


def load_segments(session_name):
    arr = np.load(SEGMENT_DIR / session_name, allow_pickle=True)
    motifs = np.array([x["motif"]    for x in arr], dtype=np.int64)
    locs   = np.array([x["location"] for x in arr], dtype=np.int64)
    durs   = np.array([x["duration"] for x in arr], dtype=np.int64)
    return motifs, locs, durs


def collapse_segments(seq):
    """Remove consecutive duplicate motifs."""
    out = [seq[0]]
    for x in seq[1:]:
        if x != out[-1]:
            out.append(x)
    return np.array(out)


# ─────────────────────────────────────────────
# LOAD SPLITS
# ─────────────────────────────────────────────
with open(SPLITS_FILE) as f:
    splits = json.load(f)
train_sessions = splits["train"]
test_sessions  = splits["test"]
print(f"Train sessions: {len(train_sessions)}  |  Test sessions: {len(test_sessions)}")

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
cfg  = ckpt["config"]

NUM_MOTIFS = cfg["num_motifs"]
NUM_LOC    = cfg["num_locations"]
NUM_DUR    = cfg["num_duration_bins"]
WINDOW     = cfg["window_size"]
DROPOUT    = cfg.get("dropout", 0.0)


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
        self.loc_emb   = nn.Embedding(num_locations, d_model)
        self.dur_emb   = nn.Embedding(num_duration_bins, d_model)
        self.pos       = nn.Parameter(torch.zeros(1, window_size, d_model))
        self.emb_drop  = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            batch_first=True,
            dropout=dropout,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, n_layers)
        self.head    = nn.Linear(d_model, num_motifs)

    def forward(self, m, l, d):
        T = m.shape[1]
        h = self.emb_drop(
            self.motif_emb(m)
            + self.loc_emb(l)
            + self.dur_emb(d)
            + self.pos[:, :T]
        )
        mask = torch.triu(torch.ones(T, T, device=m.device), diagonal=1).bool()
        return self.head(self.encoder(h, mask))


model = SegmentTransformer(
    NUM_MOTIFS, NUM_LOC, NUM_DUR,
    window_size=WINDOW,
    dropout=DROPOUT,
).to(DEVICE)
model.load_state_dict(ckpt["model_state"])
model.eval()
print(f"Model loaded from {CHECKPOINT}  (val top-3 = {ckpt.get('val_top3', 'n/a')})")

# ─────────────────────────────────────────────
# BUILD DATA GRAMMAR  (empirical transitions)
# ─────────────────────────────────────────────
print("\n[1] Building data grammar …")
data_counts = defaultdict(Counter)
dur_by_motif = defaultdict(list)

for sname in test_sessions:
    motifs, _, durs = load_segments(sname)
    motifs_c = collapse_segments(motifs)
    for a, b in zip(motifs_c[:-1], motifs_c[1:]):
        data_counts[int(a)][int(b)] += 1
    for m, d in zip(motifs, durs):
        dur_by_motif[int(m)].append(int(d))

data_grammar = {}
for src, dsts in data_counts.items():
    total = sum(dsts.values())
    data_grammar[src] = {dst: c / total for dst, c in dsts.items()}

# ─────────────────────────────────────────────
# BUILD MODEL GRAMMAR  (transformer top-k)
# ─────────────────────────────────────────────
print("[2] Building model grammar …")
model_counts = defaultdict(Counter)

for sname in test_sessions:
    motifs, locs, durs = load_segments(sname)
    if len(motifs) <= CONTEXT:
        continue
    for i in range(CONTEXT, len(motifs)):
        xb = torch.tensor(motifs[i-CONTEXT:i], dtype=torch.long, device=DEVICE).unsqueeze(0)
        xl = torch.tensor(locs  [i-CONTEXT:i], dtype=torch.long, device=DEVICE).unsqueeze(0)
        xd = torch.tensor(
            [bucket_duration(d) for d in durs[i-CONTEXT:i]],
            dtype=torch.long, device=DEVICE
        ).unsqueeze(0)
        with torch.no_grad():
            logits = model(xb, xl, xd)[0, -1]
            topk   = logits.topk(TOPK_MODEL).indices.cpu().numpy()
        src = int(motifs[i-1])
        for tgt in topk:
            model_counts[src][int(tgt)] += 1

model_grammar = {}
for src, dsts in model_counts.items():
    total = sum(dsts.values())
    model_grammar[src] = {dst: c / total for dst, c in dsts.items()}

# ─────────────────────────────────────────────
# FIG 1 — THREE-PANEL GRAMMAR GRAPHS
# ─────────────────────────────────────────────
if HAS_NX:
    print("[3] Drawing grammar graphs …")

    def edge_width(p):
        return 1.5 + 3.0 * np.log10(1.0 + 100 * p)

    def build_graph(grammar, min_prob):
        G = nx.DiGraph()
        for src, dsts in grammar.items():
            for dst, p in dsts.items():
                if p >= min_prob:
                    G.add_edge(src, dst, weight=p)
        return G

    G_data  = build_graph(data_grammar,  MIN_DATA_PROB)
    G_model = build_graph(model_grammar, MIN_MODEL_PROB)

    # Shared layout — computed once on the data graph
    all_nodes = set(G_data.nodes()) | set(G_model.nodes())
    G_layout  = nx.DiGraph()
    G_layout.add_nodes_from(all_nodes)
    G_layout.add_edges_from(G_data.edges())
    pos = nx.spring_layout(G_layout, seed=42, k=1.5, iterations=300)

    def _draw_panel(ax, G, edge_color, title):
        if len(G.edges()) == 0:
            ax.set_title(title)
            ax.axis("off")
            return
        widths = [edge_width(d["weight"]) for _, _, d in G.edges(data=True)]
        # Only draw nodes that appear in this graph
        sub_pos = {n: pos[n] for n in G.nodes() if n in pos}
        nx.draw_networkx_nodes(G, sub_pos, ax=ax, node_size=500,
                               node_color="lightgray", edgecolors="black")
        nx.draw_networkx_edges(G, sub_pos, ax=ax, edge_color=edge_color,
                               width=widths, arrows=True, arrowsize=12, alpha=0.85)
        nx.draw_networkx_labels(G, sub_pos, ax=ax, font_size=8)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    # Overlay graph
    G_overlay = nx.DiGraph()
    all_edges  = set(G_data.edges()) | set(G_model.edges())
    overlay_colors = []
    for u, v in all_edges:
        in_d = G_data.has_edge(u, v)
        in_m = G_model.has_edge(u, v)
        if in_d and in_m:
            p     = 0.5 * (G_data[u][v]["weight"] + G_model[u][v]["weight"])
            color = "purple"
        elif in_d:
            p     = G_data[u][v]["weight"]
            color = "tab:blue"
        else:
            p     = G_model[u][v]["weight"]
            color = "tab:red"
        G_overlay.add_edge(u, v, weight=p, color=color)
        overlay_colors.append(color)

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    _draw_panel(axes[0], G_data,  "tab:blue", "Data Grammar")
    _draw_panel(axes[1], G_model, "tab:red",  "Model Grammar")

    # Overlay panel
    ax = axes[2]
    if len(G_overlay.edges()) > 0:
        ov_pos    = {n: pos[n] for n in G_overlay.nodes() if n in pos}
        ov_widths = [edge_width(d["weight"]) for _, _, d in G_overlay.edges(data=True)]
        ov_cols   = [d["color"] for _, _, d in G_overlay.edges(data=True)]
        nx.draw_networkx_nodes(G_overlay, ov_pos, ax=ax, node_size=500,
                               node_color="lightgray", edgecolors="black")
        nx.draw_networkx_edges(G_overlay, ov_pos, ax=ax, edge_color=ov_cols,
                               width=ov_widths, arrows=True, arrowsize=12, alpha=0.9)
        nx.draw_networkx_labels(G_overlay, ov_pos, ax=ax, font_size=8)
    legend_patches = [
        mpatches.Patch(color="purple",    label="Shared"),
        mpatches.Patch(color="tab:blue",  label="Data only"),
        mpatches.Patch(color="tab:red",   label="Model only"),
    ]
    ax.legend(handles=legend_patches, loc="upper right", fontsize=8)
    ax.set_title("Grammar Overlay", fontsize=11)
    ax.axis("off")

    fig.suptitle("Segment-Level Behavior Grammar", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "grammar_graphs.pdf", dpi=150)
    fig.savefig(OUT_DIR / "grammar_graphs.png", dpi=150)
    plt.close(fig)
    print(f"  Saved grammar_graphs.pdf/png")

# ─────────────────────────────────────────────
# FIG 2 — GRAMMAR VALIDATION
# ─────────────────────────────────────────────
print("[4] Computing grammar validation metrics …")

data_edges  = {
    (src, dst)
    for src, dsts in data_grammar.items()
    for dst, p in dsts.items()
    if p >= MIN_DATA_PROB
}
model_edges = {
    (src, dst)
    for src, dsts in model_grammar.items()
    for dst, p in dsts.items()
    if p >= MIN_MODEL_PROB
}

TP = len(data_edges & model_edges)
FP = len(model_edges - data_edges)
FN = len(data_edges - model_edges)

precision = TP / max(1, TP + FP)
recall    = TP / max(1, TP + FN)
f1        = 2 * precision * recall / max(1e-9, precision + recall)

print(f"  Precision={precision:.3f}  Recall={recall:.3f}  F1={f1:.3f}")

shared_edges = sorted(data_edges & model_edges)
data_p  = [data_grammar [s][d] for s, d in shared_edges if d in data_grammar .get(s, {})]
model_p = [model_grammar[s][d] for s, d in shared_edges if d in model_grammar.get(s, {})]

# Trim to same length (should already match)
n_shared = min(len(data_p), len(model_p))
data_p   = data_p [:n_shared]
model_p  = model_p[:n_shared]

if n_shared >= 3:
    rho, pval = stats.spearmanr(data_p, model_p)
else:
    rho, pval = float("nan"), float("nan")
print(f"  Shared edges={n_shared}  Spearman ρ={rho:.3f}  p={pval:.3g}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

# Bar: P / R / F1
ax = axes[0]
bars = ax.bar(["Precision", "Recall", "F1"], [precision, recall, f1],
              color=["#4477aa", "#66ccee", "#228833"])
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("Grammar Edge Validation", fontweight="bold")
for bar, val in zip(bars, [precision, recall, f1]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
            f"{val:.2f}", ha="center", va="bottom", fontsize=10)

# Scatter: shared edge probability correlation
ax = axes[1]
if n_shared >= 3:
    ax.scatter(data_p, model_p, alpha=0.6, s=20, color="#aa3377")
    # trend line
    xfit = np.linspace(min(data_p), max(data_p), 100)
    slope, intercept, *_ = stats.linregress(data_p, model_p)
    ax.plot(xfit, slope * xfit + intercept, "k--", linewidth=1)
    ax.set_xlabel("Data edge probability")
    ax.set_ylabel("Model edge probability")
    ax.set_title(f"Shared Edge Agreement  (ρ={rho:.2f}, n={n_shared})", fontweight="bold")
else:
    ax.text(0.5, 0.5, "Too few shared edges", ha="center", va="center",
            transform=ax.transAxes, fontsize=11, color="gray")
    ax.set_title("Shared Edge Agreement")

plt.tight_layout()
fig.savefig(OUT_DIR / "grammar_validation.pdf", dpi=150)
fig.savefig(OUT_DIR / "grammar_validation.png", dpi=150)
plt.close(fig)
print(f"  Saved grammar_validation.pdf/png")

# ─────────────────────────────────────────────
# FIG 3 — BIOLOGICAL ROLES
# ─────────────────────────────────────────────
print("[5] Computing biological roles …")

# Degree = number of unique grammar-graph neighbours above the prob threshold
# (same graph already built for the grammar figure, or rebuilt here if nx absent)
all_motifs = list(range(NUM_MOTIFS))

if HAS_NX:
    in_deg  = Counter()
    out_deg = Counter()
    for a, b in G_data.edges():
        out_deg[a] += 1
        in_deg [b] += 1
    in_vals  = np.array([in_deg [m] for m in all_motifs], dtype=float)
    out_vals = np.array([out_deg[m] for m in all_motifs], dtype=float)
else:
    # Fallback: count unique destinations / sources above min_prob threshold
    in_deg  = Counter()
    out_deg = Counter()
    for src, dsts in data_grammar.items():
        for dst, p in dsts.items():
            if p >= MIN_DATA_PROB:
                out_deg[src] += 1
                in_deg [dst] += 1
    in_vals  = np.array([in_deg [m] for m in all_motifs], dtype=float)
    out_vals = np.array([out_deg[m] for m in all_motifs], dtype=float)

mean_dur = np.array([
    np.mean(dur_by_motif[m]) if dur_by_motif[m] else 0
    for m in all_motifs
])

# Role classification by 70th-percentile split (matches archived approach)
in_thresh  = np.percentile(in_vals,  70)
out_thresh = np.percentile(out_vals, 70)

roles  = []
colors = []
for iv, ov in zip(in_vals, out_vals):
    if iv >= in_thresh and ov >= out_thresh:
        roles.append("Hub");    colors.append("#cc3311")
    elif iv >= in_thresh:
        roles.append("Sink");   colors.append("#0077bb")
    elif ov >= out_thresh:
        roles.append("Source"); colors.append("#009988")
    else:
        roles.append("Relay");  colors.append("#aaaaaa")

role_patches = [
    mpatches.Patch(color="#cc3311", label="Hub   (high in & out)"),
    mpatches.Patch(color="#0077bb", label="Sink  (high in, low out)"),
    mpatches.Patch(color="#009988", label="Source (low in, high out)"),
    mpatches.Patch(color="#aaaaaa", label="Relay (low in & out)"),
]

fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(
    in_vals, out_vals,
    c=mean_dur, cmap="plasma",
    s=120, alpha=0.85,
    edgecolors=colors, linewidths=2.5,
)
cbar = plt.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label("Mean duration (frames)", fontsize=10)

for i, m in enumerate(all_motifs):
    ax.annotate(str(m), (in_vals[i], out_vals[i]),
                fontsize=7, ha="center", va="bottom",
                xytext=(0, 4), textcoords="offset points")

ax.axvline(in_thresh,  color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
ax.axhline(out_thresh, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
ax.set_xlabel("In-degree (transition count)", fontsize=11)
ax.set_ylabel("Out-degree (transition count)", fontsize=11)
ax.set_title("Motif Biological Roles", fontsize=12, fontweight="bold")
ax.legend(handles=role_patches, fontsize=8, loc="upper left")

plt.tight_layout()
fig.savefig(OUT_DIR / "biological_roles.pdf", dpi=150)
fig.savefig(OUT_DIR / "biological_roles.png", dpi=150)
plt.close(fig)
print(f"  Saved biological_roles.pdf/png")

# ─────────────────────────────────────────────
# FIG 4 — TEACHER-FORCED TOP-3 STRIPES
# ─────────────────────────────────────────────
print("[6] Generating teacher-forced prediction strip …")

# Colour palette for motifs (up to 32 motifs)
rng = np.random.default_rng(0)
palette = rng.uniform(0.2, 0.95, size=(max(NUM_MOTIFS, 32), 3)).astype(np.float32)

sname = test_sessions[min(STRIPE_SESSION, len(test_sessions) - 1)]
motifs_s, locs_s, durs_s = load_segments(sname)
T_total = len(motifs_s)

if T_total > CONTEXT + STRIPE_LEN:
    start  = CONTEXT
    end    = min(T_total, start + STRIPE_LEN)
    n_pred = end - start

    gt_strip    = np.zeros((1, n_pred, 3), dtype=np.float32)
    pred_strips = [np.zeros((1, n_pred, 3), dtype=np.float32) for _ in range(TOPK_MODEL)]
    correct_row = np.zeros((1, n_pred, 3), dtype=np.float32)

    for step in range(n_pred):
        i = start + step
        xb = torch.tensor(motifs_s[i-CONTEXT:i], dtype=torch.long, device=DEVICE).unsqueeze(0)
        xl = torch.tensor(locs_s  [i-CONTEXT:i], dtype=torch.long, device=DEVICE).unsqueeze(0)
        xd = torch.tensor(
            [bucket_duration(d) for d in durs_s[i-CONTEXT:i]],
            dtype=torch.long, device=DEVICE
        ).unsqueeze(0)
        with torch.no_grad():
            logits = model(xb, xl, xd)[0, -1]
            topk   = logits.topk(TOPK_MODEL).indices.cpu().numpy()

        gt  = int(motifs_s[i])
        hit = gt in topk

        gt_strip[0, step]    = palette[gt]
        for k, t in enumerate(topk):
            pred_strips[k][0, step] = palette[t]
        correct_row[0, step] = [0.2, 0.8, 0.2] if hit else [0.9, 0.2, 0.2]

    n_rows  = 2 + TOPK_MODEL   # gt + k predictions + correct
    heights = [0.8] + [0.5] * TOPK_MODEL + [0.5]
    fig, axes = plt.subplots(
        n_rows, 1,
        figsize=(14, sum(heights) + 0.6),
        gridspec_kw={"height_ratios": heights},
    )
    fig.suptitle(
        f"Teacher-Forced Predictions  (session: {sname})", fontsize=11, fontweight="bold"
    )

    axes[0].imshow(gt_strip, aspect="auto", interpolation="nearest")
    axes[0].set_yticks([0]); axes[0].set_yticklabels(["Ground truth"], fontsize=8)
    axes[0].set_xticks([])

    for k in range(TOPK_MODEL):
        axes[k+1].imshow(pred_strips[k], aspect="auto", interpolation="nearest")
        axes[k+1].set_yticks([0])
        axes[k+1].set_yticklabels([f"Top-{k+1}"], fontsize=8)
        axes[k+1].set_xticks([])

    axes[-1].imshow(correct_row, aspect="auto", interpolation="nearest")
    axes[-1].set_yticks([0]); axes[-1].set_yticklabels(["Correct?"], fontsize=8)
    axes[-1].set_xlabel("Time (segments)", fontsize=9)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "teacher_forced_stripes.pdf", dpi=150)
    fig.savefig(OUT_DIR / "teacher_forced_stripes.png", dpi=150)
    plt.close(fig)
    print(f"  Saved teacher_forced_stripes.pdf/png")
else:
    print(f"  Session too short for stripe plot (need > {CONTEXT + STRIPE_LEN} steps); skipping")

# ─────────────────────────────────────────────
# FIG 5 — DURATION-CONDITIONED GRAMMAR GRAPHS
# ─────────────────────────────────────────────
if HAS_NX:
    print("[7] Building duration-conditioned grammar graphs …")

    def duration_class(d):
        if d < 8:   return "short"
        if d < 64:  return "medium"
        return "long"

    dur_grammars = {k: defaultdict(Counter) for k in ("short", "medium", "long")}
    for sname in test_sessions:
        motifs, _, durs = load_segments(sname)
        for i in range(len(motifs) - 1):
            cls = duration_class(int(durs[i]))
            dur_grammars[cls][int(motifs[i])][int(motifs[i+1])] += 1

    dur_colors = {"short": "#ee7733", "medium": "#009988", "long": "#332288"}

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    for ax, cls in zip(axes, ("short", "medium", "long")):
        gram = {
            src: {dst: c / sum(d.values()) for dst, c in d.items()}
            for src, d in dur_grammars[cls].items()
        }
        G = nx.DiGraph()
        for src, dsts in gram.items():
            for dst, p in dsts.items():
                if p >= MIN_DATA_PROB:
                    G.add_edge(src, dst, weight=p)

        if len(G.edges()) == 0:
            ax.set_title(f"{cls.capitalize()} Duration", fontsize=11)
            ax.axis("off")
            continue

        sub_pos = {n: pos[n] for n in G.nodes() if n in pos}
        widths  = [edge_width(d["weight"]) for _, _, d in G.edges(data=True)]
        nx.draw_networkx_nodes(G, sub_pos, ax=ax, node_size=500,
                               node_color="lightgray", edgecolors="black")
        nx.draw_networkx_edges(G, sub_pos, ax=ax, edge_color=dur_colors[cls],
                               width=widths, arrows=True, arrowsize=12, alpha=0.85)
        nx.draw_networkx_labels(G, sub_pos, ax=ax, font_size=8)
        ax.set_title(f"{cls.capitalize()} Duration  ({len(G.edges())} edges)", fontsize=11)
        ax.axis("off")

    fig.suptitle("Duration-Conditioned Behavior Grammar", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "grammar_duration_conditioned.pdf", dpi=150)
    fig.savefig(OUT_DIR / "grammar_duration_conditioned.png", dpi=150)
    plt.close(fig)
    print(f"  Saved grammar_duration_conditioned.pdf/png")

# ─────────────────────────────────────────────
print(f"\n✅  All outputs saved to {OUT_DIR.resolve()}")
