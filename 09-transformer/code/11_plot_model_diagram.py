#!/usr/bin/env python3
"""
Publication-quality architecture diagram for the SegmentTransformer model.

Output: figures/model_diagram/segment_transformer_diagram.pdf + .png
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path("figures/model_diagram")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── colour palette ────────────────────────────────────────────────────────────
C_INPUT   = "#dce8f5"   # light blue — inputs
C_EMB     = "#d4ecd4"   # light green — embeddings
C_SUM     = "#fff3cd"   # light yellow — sum / dropout
C_ATTN    = "#ede0f5"   # light purple — attention
C_FFN     = "#fde8d8"   # light orange — feed-forward
C_NORM    = "#f0f0f0"   # light grey — layer norm
C_HEAD    = "#fad4d4"   # light red — output head
C_FRAME   = "#e8e8e8"   # transformer layer frame
C_ARROW   = "#444444"
C_TEXT    = "#111111"
C_DIM     = "#666666"   # dimension annotations
C_BORDER  = "#888888"

# ─── figure setup ──────────────────────────────────────────────────────────────
FIG_W, FIG_H = 7.5, 10.2   # canvas height trimmed to actual content height
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")

# ─── helpers ───────────────────────────────────────────────────────────────────
def box(x, y, w, h, color, label, sublabel=None, lfs=9, slfs=7.5,
        radius=0.18, border=C_BORDER, lw=1.0, bold=False):
    """Draw a rounded-corner box and return its centre (cx, cy)."""
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=color, edgecolor=border, linewidth=lw,
    )
    ax.add_patch(rect)
    cx, cy = x + w / 2, y + h / 2
    weight = "bold" if bold else "normal"
    ax.text(cx, cy + (0.10 if sublabel else 0), label,
            ha="center", va="center", fontsize=lfs,
            color=C_TEXT, fontweight=weight)
    if sublabel:
        ax.text(cx, cy - 0.13, sublabel,
                ha="center", va="center", fontsize=slfs,
                color=C_DIM, style="italic")
    return cx, cy

def arrow(x1, y1, x2, y2, style="->"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=C_ARROW,
                                lw=1.1, connectionstyle="arc3,rad=0.0"))

def dim_label(x, y, text):
    ax.text(x, y, text, ha="left", va="center",
            fontsize=7, color=C_DIM, style="italic")

def section_brace(x0, x1, y, label, color="#888888"):
    """Horizontal brace / bracket label below a group of boxes."""
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="|-|,widthA=0.3,widthB=0.3",
                                color=color, lw=0.8))
    ax.text((x0 + x1) / 2, y - 0.12, label,
            ha="center", va="top", fontsize=7, color=color)


# ════════════════════════════════════════════════════════════════════════════════
# LAYOUT — bottom-to-top
# ════════════════════════════════════════════════════════════════════════════════

CX = FIG_W / 2          # horizontal centre
BW = 4.8                # standard box width
BH = 0.48               # standard box height
BX = CX - BW / 2        # left edge of centred box

# ── (A) INPUT TOKENS ───────────────────────────────────────────────────────────
Y_INPUT = 0.55
EW = 1.40               # embedding box width
GAP = 0.10
EX_M = CX - EW - GAP/2 - EW/2 - 0.05   # motif box left edge
EX_L = CX - EW / 2                        # loc box left edge
EX_D = CX + GAP/2 + EW/2 + 0.05          # dur box left edge

bx_m = EX_M;  bx_l = EX_L;  bx_d = EX_D

# Three input token boxes
box(bx_m, Y_INPUT, EW, BH, C_INPUT, "Motif  $m_t$",    "21 classes",  lfs=8.5, slfs=7)
box(bx_l, Y_INPUT, EW, BH, C_INPUT, "Location  $l_t$", "14 classes",  lfs=8.5, slfs=7)
box(bx_d, Y_INPUT, EW, BH, C_INPUT, "Duration  $d_t$", "12 bins",     lfs=8.5, slfs=7)

# sequence bracket
section_brace(bx_m, bx_d + EW, Y_INPUT - 0.01,
              "Input sequence   t = 1 … T    (T = 64 segments)", "#777777")

ax.text(CX, Y_INPUT + BH + 0.08, "Input Tokens", ha="center", va="bottom",
        fontsize=7.5, color=C_DIM, style="italic")

# ── (B) EMBEDDING TABLES ───────────────────────────────────────────────────────
Y_EMB = Y_INPUT + BH + 0.52

box(bx_m, Y_EMB, EW, BH, C_EMB, "Motif Emb.",     "21 × 128",  lfs=8.5, slfs=7)
box(bx_l, Y_EMB, EW, BH, C_EMB, "Location Emb.",  "14 × 128",  lfs=8.5, slfs=7)
box(bx_d, Y_EMB, EW, BH, C_EMB, "Duration Emb.",  "12 × 128",  lfs=8.5, slfs=7)

# Positional encoding — narrower, to the right of the triple
Y_POS = Y_EMB
PW = 0.72
PX = bx_d + EW + 0.12
box(PX, Y_POS, PW, BH, C_EMB, "Pos.", "64 × 128", lfs=8, slfs=6.5)

# arrows from inputs → embeddings
for bx in [bx_m, bx_l, bx_d]:
    arrow(bx + EW/2, Y_INPUT + BH, bx + EW/2, Y_EMB)

ax.text(CX, Y_EMB + BH + 0.06, "Embedding Lookups   (d\u2098\u2092\u1d48\u2091\u2097 = 128)",
        ha="center", va="bottom", fontsize=7.5, color=C_DIM, style="italic")

# ── (C) SUM + DROPOUT ──────────────────────────────────────────────────────────
Y_SUM = Y_EMB + BH + 0.52
box(BX, Y_SUM, BW, BH, C_SUM,
    "Element-wise Sum  +  Positional Encoding  →  Dropout (p = 0.20)",
    sublabel="output: T × 128", lfs=8.5, slfs=7.5)

# collect arrows from all four embedding boxes into the sum box
for bx in [bx_m, bx_l, bx_d]:
    arrow(bx + EW/2, Y_EMB + BH, CX, Y_SUM, style="->")
# pos encoding arrow
arrow(PX + PW/2, Y_POS + BH, CX, Y_SUM, style="->")

# ── (D) TRANSFORMER LAYER FRAME ────────────────────────────────────────────────
Y_FRAME = Y_SUM + BH + 0.50
FRAME_W = BW + 0.6
FRAME_H = 3.35
FRAME_X = CX - FRAME_W / 2

frame = FancyBboxPatch(
    (FRAME_X, Y_FRAME), FRAME_W, FRAME_H,
    boxstyle="round,pad=0,rounding_size=0.2",
    facecolor=C_FRAME, edgecolor="#aaaaaa", linewidth=1.2,
    linestyle="--",
)
ax.add_patch(frame)
ax.text(FRAME_X + FRAME_W - 0.14, Y_FRAME + FRAME_H - 0.15,
        "× 4", ha="right", va="top", fontsize=10,
        color="#555555", fontweight="bold", style="italic")
ax.text(FRAME_X + FRAME_W / 2, Y_FRAME - 0.01,
        "Transformer Encoder Layer  (N = 4 identical layers)",
        ha="center", va="top", fontsize=7.5, color="#666666", style="italic")

# arrow into frame
arrow(CX, Y_SUM + BH, CX, Y_FRAME + 0.05)

IBW = BW - 0.10     # inner box width
IBX = CX - IBW / 2  # inner box left edge
IH  = 0.44          # inner box height
IGAP = 0.28          # vertical gap between inner boxes

# residual stream x-positions
RES_X = IBX - 0.38

def res_arrow(y_top_src, y_bottom_src, y_mid_dst, label="residual"):
    """L-shaped residual connection: down the left side of the frame."""
    rx = RES_X
    # vertical line down
    ax.annotate("", xy=(rx, y_mid_dst), xytext=(rx, y_top_src),
                arrowprops=dict(arrowstyle="->", color="#aaaaaa", lw=1.0,
                                connectionstyle="arc3,rad=0.0"))
    # short horizontal jog to the box
    ax.annotate("", xy=(IBX, y_mid_dst), xytext=(rx, y_mid_dst),
                arrowprops=dict(arrowstyle="->", color="#aaaaaa", lw=1.0,
                                connectionstyle="arc3,rad=0.0"))
    ax.text(rx - 0.04, (y_top_src + y_mid_dst) / 2, "+",
            ha="right", va="center", fontsize=9, color="#999999")

# — Sub-layer 1: Multi-Head Causal Self-Attention ——————————————————————————
Y_A = Y_FRAME + 0.30
box(IBX, Y_A, IBW, IH, C_ATTN,
    "Multi-Head Causal Self-Attention",
    "4 heads  |  causal mask  |  dropout = 0.20",
    lfs=8.5, slfs=7)

# — Add & Norm 1 ———————————————————————————————————————————————————————————
Y_N1 = Y_A + IH + IGAP
box(IBX, Y_N1, IBW, IH, C_NORM, "Add & LayerNorm", lfs=8.5)
arrow(CX, Y_A + IH, CX, Y_N1)
# residual skip around attention: from just above attn box to mid of Add&Norm
res_arrow(Y_N1 + IH, Y_A, Y_N1 + IH / 2)

# — Sub-layer 2: Feed-Forward ——————————————————————————————————————————————
Y_F = Y_N1 + IH + IGAP
box(IBX, Y_F, IBW, IH, C_FFN,
    "Position-wise Feed-Forward  (GELU)",
    "128 → 512 → 128   |  dropout = 0.20",
    lfs=8.5, slfs=7)
arrow(CX, Y_N1 + IH, CX, Y_F)

# — Add & Norm 2 ———————————————————————————————————————————————————————————
Y_N2 = Y_F + IH + IGAP
box(IBX, Y_N2, IBW, IH, C_NORM, "Add & LayerNorm", lfs=8.5)
arrow(CX, Y_F + IH, CX, Y_N2)
# residual skip around FFN: from just above FFN box to mid of Add&Norm
res_arrow(Y_N2 + IH, Y_F, Y_N2 + IH / 2)

dim_label(IBX + IBW + 0.06, (Y_A + Y_N2 + IH) / 2, "T × 128")

# arrow out of frame
Y_FRAME_TOP = Y_FRAME + FRAME_H
arrow(CX, Y_N2 + IH, CX, Y_FRAME_TOP + 0.04)

# ── (E) OUTPUT HEAD ────────────────────────────────────────────────────────────
Y_HEAD = Y_FRAME_TOP + 0.50
box(BX, Y_HEAD, BW, BH, C_HEAD,
    "Linear Head   (last time-step only)",
    "128 → 21", lfs=8.5, slfs=7.5)
dim_label(BX + BW + 0.08, Y_HEAD + BH / 2, "21")

arrow(CX, Y_FRAME_TOP + 0.04, CX, Y_HEAD)

# ── (F) OUTPUT ─────────────────────────────────────────────────────────────────
Y_OUT = Y_HEAD + BH + 0.50
box(BX, Y_OUT, BW, BH, C_INPUT,
    "Next-Motif Prediction",
    "softmax over 21 behaviour motifs", lfs=9, slfs=7.5, bold=True)
arrow(CX, Y_HEAD + BH, CX, Y_OUT)

# ── Title ───────────────────────────────────────────────────────────────────────
ax.text(CX, Y_OUT + BH + 0.30,
        "SegmentTransformer",
        ha="center", va="bottom", fontsize=13,
        fontweight="bold", color=C_TEXT)
ax.text(CX, Y_OUT + BH + 0.56,
        "Causal next-motif prediction from behaviour segment sequences",
        ha="center", va="bottom", fontsize=8.5,
        color=C_DIM, style="italic")

# ── Legend ──────────────────────────────────────────────────────────────────────
legend_items = [
    (C_INPUT, "Input / Output tokens"),
    (C_EMB,   "Embedding tables"),
    (C_SUM,   "Summation + Dropout"),
    (C_ATTN,  "Self-Attention"),
    (C_FFN,   "Feed-Forward Network"),
    (C_NORM,  "Add & LayerNorm"),
    (C_HEAD,  "Output Head"),
]
LX, LY = 0.18, Y_INPUT - 0.05
ax.text(LX, LY, "Legend", fontsize=7.5, fontweight="bold", color=C_DIM, va="top")
for i, (color, label) in enumerate(legend_items):
    ry = LY - 0.30 - i * 0.24
    rect = FancyBboxPatch((LX, ry - 0.09), 0.26, 0.18,
                          boxstyle="round,pad=0,rounding_size=0.04",
                          facecolor=color, edgecolor=C_BORDER, linewidth=0.7)
    ax.add_patch(rect)
    ax.text(LX + 0.32, ry, label, fontsize=6.8, va="center", color=C_TEXT)

# ── save ────────────────────────────────────────────────────────────────────────
plt.tight_layout(pad=0.2)
fig.savefig(OUT_DIR / "segment_transformer_diagram.pdf", dpi=200, bbox_inches="tight")
fig.savefig(OUT_DIR / "segment_transformer_diagram.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"✅  Saved to {OUT_DIR.resolve()}")
