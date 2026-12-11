#!/usr/bin/env python3
"""
Publication figure: segment creation pipeline.

Panel A — Raw frame-level sequence (motif per frame + location zones)
Panel B — Run-length collapsed segments (motif · duration · mode location)
Panel C — Duration bucketing (12 log-spaced bins)
Panel D — Sliding-window training dataset construction (T = 64)
"""

from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.gridspec import GridSpec
import matplotlib.cm as cm

OUT_DIR = Path("figures/model_diagram")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── colour palettes ───────────────────────────────────────────────────────────
_cmap21 = matplotlib.colormaps.get_cmap("tab20b").resampled(21)
MOTIF_COLORS = {i: _cmap21(i / 20) for i in range(21)}

_cmap14 = matplotlib.colormaps.get_cmap("Set3").resampled(14)
LOC_COLORS = {i: _cmap14(i / 13) for i in range(14)}

LOC_NAMES = [
    "Tunnel", "Tunnel Zone", "Pot 1", "Pot 1 Zone",
    "Pot 2", "Pot 2 Zone", "Pot 3", "Pot 3 Zone",
    "Pot 4", "Pot 4 Zone", "Center", "Intermediate",
    "Wall", "Unknown",
]
LOC_SHORT = [
    "Tun.", "Tun.Z", "Pot1", "Pot1Z",
    "Pot2", "Pot2Z", "Pot3", "Pot3Z",
    "Pot4", "Pot4Z", "Ctr.", "Intrm.",
    "Wall", "Unk.",
]

DURATION_BINS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

def bucket_duration(d):
    for i, b in enumerate(DURATION_BINS):
        if d <= b:
            return i
    return len(DURATION_BINS)

# ── example sequence (22 frames → 6 segments) ─────────────────────────────────
MOTIFS = np.array([3, 3, 3, 3,  7, 7,  8, 8, 8, 8, 8,  2, 2,  14, 14, 14, 14,  5, 5,  11, 11, 11])
LOCS   = np.array([3, 3, 3, 4,  6, 6,  9, 9, 9, 9, 9,  6, 7,  11, 11, 11, 12,   5, 5,   8,  8,  8])
N = len(MOTIFS)


def build_segments(motifs, locs):
    segs = []
    start = 0
    for i in range(1, len(motifs) + 1):
        if i == len(motifs) or motifs[i] != motifs[start]:
            sl = locs[start:i]
            mode_loc = Counter(sl.tolist()).most_common(1)[0][0]
            segs.append({
                "motif":    int(motifs[start]),
                "duration": i - start,
                "location": int(mode_loc),
                "start":    start,
                "end":      i,
            })
            if i < len(motifs):
                start = i
    return segs


segments = build_segments(MOTIFS, LOCS)

# ── figure ────────────────────────────────────────────────────────────────────
FIG_W, FIG_H = 10.0, 10.5
fig = plt.figure(figsize=(FIG_W, FIG_H))

gs = GridSpec(
    3, 2, figure=fig,
    height_ratios=[1.3, 2.0, 2.4],
    hspace=0.65, wspace=0.32,
    left=0.08, right=0.97,
    top=0.94, bottom=0.05,
)
ax_a = fig.add_subplot(gs[0, :])   # full width
ax_b = fig.add_subplot(gs[1, :])   # full width
ax_c = fig.add_subplot(gs[2, 0])
ax_d = fig.add_subplot(gs[2, 1])

C_ARROW = "#555555"

def label_panel(ax, letter, fontsize=11):
    ax.text(-0.02, 1.08, f"({letter})", transform=ax.transAxes,
            fontsize=fontsize, fontweight="bold", va="top", ha="right", color="#222222")


# ══════════════════════════════════════════════════════════════════════════════
# PANEL A — Raw frame sequence
# ══════════════════════════════════════════════════════════════════════════════
ax = ax_a
ax.set_xlim(-0.5, N + 0.5)
ax.set_ylim(0, 1)
ax.axis("off")
label_panel(ax, "A")

FRAME_Y0, FRAME_Y1 = 0.30, 0.90    # motif strip
LOC_Y0,   LOC_Y1   = 0.05, 0.25    # location strip

for i, (m, lc) in enumerate(zip(MOTIFS, LOCS)):
    # motif-coloured square
    mc = MOTIF_COLORS[m]
    rect = Rectangle((i, FRAME_Y0), 1, FRAME_Y1 - FRAME_Y0,
                      facecolor=mc, edgecolor="white", linewidth=0.6)
    ax.add_patch(rect)
    # motif label
    lum = 0.299 * mc[0] + 0.587 * mc[1] + 0.114 * mc[2]
    txt_c = "white" if lum < 0.5 else "#111111"
    ax.text(i + 0.5, (FRAME_Y0 + FRAME_Y1) / 2, str(m),
            ha="center", va="center", fontsize=7.5, color=txt_c, fontweight="bold")

    # location strip
    lrc = LOC_COLORS[lc]
    rect2 = Rectangle((i, LOC_Y0), 1, LOC_Y1 - LOC_Y0,
                       facecolor=lrc, edgecolor="white", linewidth=0.4, alpha=0.85)
    ax.add_patch(rect2)

# labels
ax.text(-0.3, (FRAME_Y0 + FRAME_Y1) / 2, "Motif",
        ha="right", va="center", fontsize=8, color="#333333", style="italic")
ax.text(-0.3, (LOC_Y0 + LOC_Y1) / 2, "Zone",
        ha="right", va="center", fontsize=8, color="#333333", style="italic")

ax.text(N / 2, 1.01,
        "Raw Frame Sequence  (one row = one frame, Δt = 125 ms)",
        ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#111111")
ax.text(N / 2, -0.05,
        f"188 sessions   ·   ~18 000 frames / session   ·   21 motif classes   ·   13 spatial zones",
        ha="center", va="top", fontsize=7.5, color="#666666", style="italic")

# ── transition arrow ──────────────────────────────────────────────────────────
ax_a.text(N / 2, -0.22,
          "Run-length encode consecutive identical motifs  ·  modal zone per segment",
          ha="center", va="center", fontsize=8.5, color=C_ARROW,
          bbox=dict(facecolor="white", edgecolor="#cccccc",
                    boxstyle="round,pad=0.3", linewidth=0.8))
ax_a.annotate("", xy=(N / 2, -0.40), xytext=(N / 2, -0.32),
              arrowprops=dict(arrowstyle="->", color=C_ARROW, lw=1.3))


# ══════════════════════════════════════════════════════════════════════════════
# PANEL B — Collapsed segments
# ══════════════════════════════════════════════════════════════════════════════
ax = ax_b
ax.set_xlim(-0.5, N + 0.5)
ax.set_ylim(0, 1)
ax.axis("off")
label_panel(ax, "B")

SEG_Y0, SEG_Y1 = 0.08, 0.90

for seg in segments:
    x0, x1 = seg["start"], seg["end"]
    m  = seg["motif"]
    d  = seg["duration"]
    lc = seg["location"]
    mc = MOTIF_COLORS[m]

    # main coloured box
    rect = FancyBboxPatch(
        (x0 + 0.06, SEG_Y0), (x1 - x0) - 0.12, SEG_Y1 - SEG_Y0,
        boxstyle="round,pad=0,rounding_size=0.15",
        facecolor=mc, edgecolor="white", linewidth=1.2,
    )
    ax.add_patch(rect)

    cx = (x0 + x1) / 2
    cy = (SEG_Y0 + SEG_Y1) / 2
    lum = 0.299 * mc[0] + 0.587 * mc[1] + 0.114 * mc[2]
    tc = "white" if lum < 0.5 else "#111111"
    width = x1 - x0

    if width >= 3:
        ax.text(cx, cy + 0.18, f"Motif  {m}",
                ha="center", va="center", fontsize=9, fontweight="bold", color=tc)
        ax.text(cx, cy - 0.04, f"{d} frames  →  bin {bucket_duration(d)}",
                ha="center", va="center", fontsize=7.5, color=tc)
        ax.text(cx, cy - 0.25, LOC_SHORT[lc],
                ha="center", va="center", fontsize=7.5, color=tc, style="italic")
    elif width >= 2:
        ax.text(cx, cy + 0.16, f"M{m}",
                ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
        ax.text(cx, cy - 0.06, f"{d}fr",
                ha="center", va="center", fontsize=7, color=tc)
        ax.text(cx, cy - 0.26, LOC_SHORT[lc],
                ha="center", va="center", fontsize=6.5, color=tc, style="italic")
    else:
        ax.text(cx, cy + 0.08, f"M{m}",
                ha="center", va="center", fontsize=8, fontweight="bold", color=tc)
        ax.text(cx, cy - 0.14, f"{d}",
                ha="center", va="center", fontsize=7, color=tc)

    # duration brace underneath
    brace_y = SEG_Y0 - 0.08
    ax.annotate("", xy=(x1 - 0.08, brace_y), xytext=(x0 + 0.08, brace_y),
                arrowprops=dict(arrowstyle="|-|,widthA=0.3,widthB=0.3",
                                color="#999999", lw=0.7))
    ax.text(cx, brace_y - 0.09, f"{d} fr.", ha="center", va="top",
            fontsize=6.5, color="#888888")

ax.text(N / 2, 1.01,
        "Segment Sequence  (run-length collapse)",
        ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#111111")

# annotation: what each segment stores
ax.text(-0.3, 0.90, "Each segment\nstores:",
        ha="right", va="top", fontsize=7.5, color="#444444")
props = dict(boxstyle="round,pad=0.3", facecolor="#f8f8f8", edgecolor="#cccccc", lw=0.7)
ax.text(-0.3, 0.55,
        "  motif id\n  duration (frames)\n  modal location",
        ha="right", va="center", fontsize=7, color="#444444", bbox=props,
        fontfamily="monospace")


# ══════════════════════════════════════════════════════════════════════════════
# PANEL C — Duration bucketing
# ══════════════════════════════════════════════════════════════════════════════
ax = ax_c
ax.axis("off")
label_panel(ax, "C")

ax.text(0.5, 1.02, "Duration Bucketing  (12 log-spaced bins)",
        ha="center", va="bottom", fontsize=9, fontweight="bold",
        transform=ax.transAxes, color="#111111")

# log-scale axis
log_vals = np.log2([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
n_bins   = len(DURATION_BINS)
x_edges  = np.append(log_vals, log_vals[-1] + 1)    # right edge of last bin

AX_Y  = 0.50   # axis line y position
BAR_H = 0.25   # bin rectangle height

bin_colors = plt.cm.YlOrRd(np.linspace(0.15, 0.85, n_bins))

for i in range(n_bins):
    x0 = x_edges[i]
    x1 = x_edges[i + 1]
    rect = Rectangle((x0, AX_Y - BAR_H / 2), x1 - x0, BAR_H,
                      facecolor=bin_colors[i], edgecolor="white", linewidth=0.7)
    ax.add_patch(rect)
    cx = (x0 + x1) / 2
    ax.text(cx, AX_Y, str(i), ha="center", va="center",
            fontsize=7, color="white", fontweight="bold")
    # tick label for bin boundary
    ax.text(x0, AX_Y - BAR_H / 2 - 0.08, str(DURATION_BINS[i]),
            ha="center", va="top", fontsize=6.5, color="#555555")

ax.text(x_edges[-1], AX_Y - BAR_H / 2 - 0.08, "∞",
        ha="center", va="top", fontsize=7, color="#555555")

# axis label
ax.text((x_edges[0] + x_edges[-1]) / 2, AX_Y - BAR_H / 2 - 0.28,
        "Duration threshold (frames, log₂ scale)",
        ha="center", va="top", fontsize=7.5, color="#444444")
ax.text((x_edges[0] + x_edges[-1]) / 2, AX_Y + BAR_H / 2 + 0.06,
        "bin index",
        ha="center", va="bottom", fontsize=7.5, color="#444444", style="italic")

# show example segment durations
example_durs = [seg["duration"] for seg in segments]
for i, d in enumerate(example_durs):
    b    = bucket_duration(d)
    x_pos = (x_edges[b] + x_edges[b + 1]) / 2
    ax.annotate(f"d={d}", xy=(x_pos, AX_Y + BAR_H / 2),
                xytext=(x_pos, AX_Y + BAR_H / 2 + 0.28 + i * 0.01),
                ha="center", va="bottom", fontsize=6.5, color="#333399",
                arrowprops=dict(arrowstyle="-", color="#9999cc", lw=0.7))

ax.set_xlim(x_edges[0] - 0.3, x_edges[-1] + 0.3)
ax.set_ylim(0, 1)

# colourbar caption
sm = plt.cm.ScalarMappable(cmap=matplotlib.colormaps["YlOrRd"],
                           norm=plt.Normalize(vmin=0, vmax=n_bins - 1))
sm.set_array([])
cax = ax.inset_axes([0.78, 0.72, 0.06, 0.22])
fig.colorbar(sm, cax=cax, orientation="vertical", ticks=[0, n_bins - 1])
cax.set_yticklabels(["short", "long"], fontsize=6)
cax.tick_params(labelsize=6, length=2)


# ══════════════════════════════════════════════════════════════════════════════
# PANEL D — Sliding window for training
# ══════════════════════════════════════════════════════════════════════════════
ax = ax_d
ax.axis("off")
label_panel(ax, "D")

ax.text(0.5, 1.02, "Sliding-Window Training Dataset  (T = 64)",
        ha="center", va="bottom", fontsize=9, fontweight="bold",
        transform=ax.transAxes, color="#111111")

T = 64          # window size
N_SHOW = 12     # number of segment boxes to show
BOX_W  = 1.0
BOX_H  = 0.28
Y_CTX  = 0.62   # y centre of context boxes
Y_TGT  = 0.18   # y centre of target

# draw N_SHOW example segment boxes (using cycling motifs for illustration)
_ex_motifs = [3, 7, 8, 2, 14, 5, 11, 0, 6, 16, 3, 9]
for j in range(N_SHOW):
    m   = _ex_motifs[j % len(_ex_motifs)]
    mc  = MOTIF_COLORS[m]
    x0  = j * BOX_W
    # highlight context window (last N_SHOW-1 boxes before target)
    alpha = 1.0 if j < N_SHOW - 1 else 0.4
    rect = FancyBboxPatch(
        (x0 + 0.05, Y_CTX - BOX_H / 2), BOX_W - 0.10, BOX_H,
        boxstyle="round,pad=0,rounding_size=0.08",
        facecolor=mc, edgecolor="white", linewidth=0.8, alpha=alpha,
    )
    ax.add_patch(rect)
    ax.text(x0 + BOX_W / 2, Y_CTX,
            str(m), ha="center", va="center", fontsize=7,
            color="white", fontweight="bold", alpha=alpha)

# ellipsis on left to show longer context
ax.text(-0.8, Y_CTX, "· · ·", ha="center", va="center",
        fontsize=14, color="#999999")

# context bracket
bracket_x0 = 0.0
bracket_x1 = (N_SHOW - 1) * BOX_W
bracket_y  = Y_CTX + BOX_H / 2 + 0.06
ax.annotate("", xy=(bracket_x1, bracket_y), xytext=(bracket_x0, bracket_y),
            arrowprops=dict(arrowstyle="|-|,widthA=0.4,widthB=0.4",
                            color="#444488", lw=1.0))
ax.text((bracket_x0 + bracket_x1) / 2, bracket_y + 0.04,
        f"Context  (T = {T} segments)",
        ha="center", va="bottom", fontsize=7.5, color="#444488")

# arrow: predict next
tgt_x = (N_SHOW - 0.5) * BOX_W
ax.annotate("", xy=(tgt_x, Y_TGT + BOX_H / 2 + 0.02),
            xytext=(tgt_x, Y_CTX - BOX_H / 2 - 0.02),
            arrowprops=dict(arrowstyle="->", color=C_ARROW, lw=1.2))

# target box
m_tgt = _ex_motifs[0]   # next motif
mc_tgt = MOTIF_COLORS[m_tgt]
tgt_rect = FancyBboxPatch(
    (tgt_x - BOX_W / 2 + 0.05, Y_TGT - BOX_H / 2), BOX_W - 0.10, BOX_H,
    boxstyle="round,pad=0,rounding_size=0.08",
    facecolor=mc_tgt, edgecolor="#cc3333", linewidth=1.5,
)
ax.add_patch(tgt_rect)
ax.text(tgt_x, Y_TGT, f"M{m_tgt}",
        ha="center", va="center", fontsize=8, color="white", fontweight="bold")
ax.text(tgt_x, Y_TGT - BOX_H / 2 - 0.08,
        "predict next\nmotif",
        ha="center", va="top", fontsize=7.5, color="#cc3333")

# caption
ax.text(0.5, 0.01,
        f"Each training step: {T} segments context  →  cross-entropy on next motif",
        ha="center", va="bottom", fontsize=7.5, color="#555555", style="italic",
        transform=ax.transAxes)

ax.set_xlim(-1.5, N_SHOW * BOX_W + 1.0)
ax.set_ylim(0, 1)


# ── overall title ─────────────────────────────────────────────────────────────
fig.text(0.515, 0.97,
         "Segment-Level Behavioral Sequence Construction",
         ha="center", va="top", fontsize=12, fontweight="bold", color="#111111")

plt.savefig(OUT_DIR / "segment_creation_pipeline.pdf", dpi=200, bbox_inches="tight")
plt.savefig(OUT_DIR / "segment_creation_pipeline.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"✅  Saved to {OUT_DIR.resolve()}")
