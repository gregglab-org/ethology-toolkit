"""03 - every figure, as PNG and as true-vector PDF, combined and panel-standalone.

Each panel is a function drawing into a supplied Axes, so the identical code
produces the panel inside its combined figure and as a standalone file in
figures/panels/.  Nothing is rasterized: text stays live and editable in the PDF
(Type-42 fonts), and colourbar solids are explicitly un-rasterized.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from scipy import stats

import common as C

C.apply_figure_style()
RAMP = C.STATES_RAMP            # 72h, 24h, Fed, +12h, +1wk  (observed axis order)
FULL = {"Fed": "Fed", "24hr fast": "24 h fast", "72hr fast": "72 h fast",
        "72hr fast + 12hr refeed": "72 h fast + 12 h refeed",
        "72hr fast + 1 week refeed": "72 h fast + 1 week refeed"}
ORDER_NOTE = ("states ordered fasted-like to fed-like by observed median "
              "pseudotime, not by calendar order")

T = lambda n: pd.read_csv(os.path.join(C.TAB, n))
SESS = T("session_pseudotime.csv")
CLR = T("session_motif_clr.csv")
CON = T("all_contrasts_motifs.csv")
ONSET = T("motif_onset.csv")
DIAG = T("axis_diagnostics.csv")
VAL = T("axis_validation.csv")
PHDIFF = T("phase_difference.csv")
CROSS = T("cross_phase_agreement.csv")
PROF = T("within_animal_phase_profile_correlation.csv")
RET = T("refeeding_return.csv")
PERM = T("permutation_tests.csv")
PROJ = T("fed_intermediate_projection.csv")
FEDM = T("fed_intermediate_per_motif.csv")


# ------------------------------------------------------------------ panels ---
def p_traj(ax, phase, letter=None):
    """Per-animal pseudotime by state, with the root marked."""
    s = SESS[SESS.phase == phase]
    for i, st in enumerate(RAMP):
        v = s.loc[s.metabolic_state == st, "pseudotime_pct"].to_numpy()
        y = i + np.random.default_rng(C.SEED + i).uniform(-.17, .17, len(v))
        ax.scatter(v, y, s=9, color=C.COLORS[st], alpha=.85, linewidths=0, zorder=3)
        ax.plot([np.median(v)] * 2, [i - .3, i + .3], color="black", lw=1.4, zorder=4)
        ax.text(102, i, f"n={len(v)}", va="center", fontsize=6, color=C.META)
    r = s[s.is_root_fasted].iloc[0]
    ax.scatter([r.pseudotime_pct], [RAMP.index(r.metabolic_state)], s=55, marker="*",
               facecolor="none", edgecolor="black", linewidths=.8, zorder=5)
    ax.annotate("root (72 h fast session\nfurthest toward fasted)",
                xy=(r.pseudotime_pct, RAMP.index(r.metabolic_state)),
                xytext=(44, 0.55), fontsize=6, color="black", ha="left",
                arrowprops=dict(arrowstyle="-", lw=.5, color="black"))
    ax.set_yticks(range(len(RAMP)))
    ax.set_yticklabels([C.SHORT[s_] for s_ in RAMP])
    ax.set_xlim(-4, 112)
    ax.set_ylim(-.6, len(RAMP) - .4)
    ax.set_xlabel("pseudotime percentile  (0 = most fasted-like, 100 = most fed-like)")
    pe = PERM[(PERM.phase == phase)].set_index("test")
    ax.set_title(f"{phase}: at 1 week, refeeding sits past Fed "
                 f"(p = {pe.loc['refeed1wk_above_Fed', 'p_perm']:.3f})\n"
                 f"12 h unresolved (p = {pe.loc['refeed12h_above_Fed', 'p_perm']:.3f})",
                 fontsize=7)
    if letter:
        C.panel_letter(ax, letter)


def p_latency(ax, phase, letter=None):
    """The axis against an outside measurement never used to build it."""
    s = SESS[(SESS.phase == phase) & SESS.latency_to_emerge.notna()]
    v = VAL[VAL.phase == phase].iloc[0]
    for st in ["72hr fast", "24hr fast", "Fed"]:
        g = s[s.metabolic_state == st]
        ax.scatter(g.pseudotime_pct, g.latency_to_emerge, s=11, color=C.COLORS[st],
                   alpha=.85, linewidths=0, label=C.SHORT[st])
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_yticks([10, 20, 50, 100, 200, 400])
    ax.set_xlabel("pseudotime percentile")
    ax.set_ylabel("latency to emerge (s)")
    ax.set_title(f"{phase}: independent check")
    ax.text(.03, .97, f"Spearman $\\rho$ = {v.spearman_pseudotime_vs_latency:.2f}\n"
                      f"partial $\\rho$ = {v.partial_spearman_controlling_unassigned:.2f}"
                      f"\n(n = {int(v.n_sessions_with_latency)} sessions)",
            transform=ax.transAxes, va="top", ha="left", fontsize=6)
    ax.legend(loc="lower right", handletextpad=.2, borderpad=.1, labelspacing=.2)
    ax.margins(0.04)
    if letter:
        C.panel_letter(ax, letter)


def p_onset(ax, phase, letter=None):
    """Real-time onset: how much of the 72 h change is already there at 24 h."""
    o = ONSET[ONSET.phase == phase]
    cls_col = {"early": "#B03A2E", "late": "#2C5985", "transient": "#E08B3C",
               "unchanged": C.META, "early_sign_flip": "#7D3C98"}
    lim = max(abs(o.delta_clr_24h_minus_Fed).max(), abs(o.delta_clr_72h_minus_Fed).max()) * 1.18
    ax.axhline(0, color=C.META, lw=.5, zorder=1)
    ax.axvline(0, color=C.META, lw=.5, zorder=1)
    ax.plot([-lim, lim], [-lim, lim], ls=":", lw=.7, color=C.META, zorder=1)
    ax.text(lim * .96, lim * .80, "change already\ncomplete at 24 h", fontsize=5.5,
            color=C.META, ha="right", va="top", rotation=0)
    for cls, g in o.groupby("onset_class"):
        ax.scatter(g.delta_clr_24h_minus_Fed, g.delta_clr_72h_minus_Fed, s=16,
                   color=cls_col[cls], label=f"{cls} (n={len(g)})", linewidths=0, zorder=3)
    top = o.reindex(o.delta_clr_72h_minus_Fed.abs().sort_values(ascending=False).index)[:4]
    for _, r in top.iterrows():
        ax.annotate(r.motif, (r.delta_clr_24h_minus_Fed, r.delta_clr_72h_minus_Fed),
                    textcoords="offset points", xytext=(5, 4), fontsize=6)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("change at 24 h vs Fed (CLR)")
    ax.set_ylabel("change at 72 h vs Fed (CLR)")
    n_e = int((o.onset_class == "early").sum())
    ax.set_title(f"{phase}: {n_e} of 21 motifs change by 24 h")
    ax.legend(loc="upper left", handletextpad=.2, borderpad=.1, labelspacing=.2)
    if letter:
        C.panel_letter(ax, letter)


def p_crossphase(ax, letter=None):
    """Same animals in both phases - internal consistency, not replication."""
    e = ONSET[ONSET.phase == "Exploration"].set_index("motif").loc[C.MOTIFS]
    f = ONSET[ONSET.phase == "Foraging"].set_index("motif").loc[C.MOTIFS]
    r = stats.pearsonr(e.g_72h_vs_Fed, f.g_72h_vs_Fed)
    lim = max(abs(e.g_72h_vs_Fed).max(), abs(f.g_72h_vs_Fed).max()) * 1.2
    ax.plot([-lim, lim], [-lim, lim], ls=":", lw=.7, color=C.META)
    ax.axhline(0, color=C.META, lw=.5); ax.axvline(0, color=C.META, lw=.5)
    agree = (np.sign(e.g_72h_vs_Fed) == np.sign(f.g_72h_vs_Fed)).to_numpy()
    ax.scatter(e.g_72h_vs_Fed[agree], f.g_72h_vs_Fed[agree], s=16, color="#2C5985",
               linewidths=0, label=f"same direction ({agree.sum()}/21)")
    if (~agree).any():
        ax.scatter(e.g_72h_vs_Fed[~agree], f.g_72h_vs_Fed[~agree], s=16, color="#B03A2E",
                   linewidths=0, label=f"opposite ({int((~agree).sum())}/21)")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("Hedges' g, 72 h vs Fed (Exploration)")
    ax.set_ylabel("Hedges' g, 72 h vs Fed (Foraging)")
    ax.set_title("Phases agree (same 94 animals)")
    ax.text(.03, .97, f"Pearson r = {r.statistic:.2f}", transform=ax.transAxes,
            va="top", fontsize=6)
    ax.legend(loc="lower right", handletextpad=.2, borderpad=.1, labelspacing=.2)
    if letter:
        C.panel_letter(ax, letter)


def p_sep(ax, phase, contrast, motif, letter=None):
    """Per-animal dot plot: green = empty gap, grey hatched = overlap with count."""
    row = CON[(CON.phase == phase) & (CON.contrast == contrast) &
              (CON.motif == motif)].iloc[0]
    a, b = row.state_A, row.state_B
    s = CLR[CLR.phase == phase]
    va = s.loc[s.metabolic_state == a, "clr_" + motif].to_numpy()
    vb = s.loc[s.metabolic_state == b, "clr_" + motif].to_numpy()
    hi, lo = (va, vb) if va.mean() >= vb.mean() else (vb, va)
    y0, y1 = hi.min(), lo.max()
    if row.separation_margin_clr > 0:
        ax.add_patch(Rectangle((-.5, y1), 2, y0 - y1, facecolor="#2E8B57", alpha=.18,
                               edgecolor="none", zorder=1))
        ax.text(.5, (y0 + y1) / 2, f"gap {row.separation_margin_clr:.2f}", ha="center",
                va="center", fontsize=6, color="#1E5B38", zorder=5)
    else:
        ax.add_patch(Rectangle((-.5, y0), 2, y1 - y0, facecolor="0.55", alpha=.30,
                               edgecolor="0.35", hatch="///", lw=.3, zorder=1))
        ax.text(.5, (y0 + y1) / 2, f"{int(row.n_overlapping_animals)} animals\noverlap",
                ha="center", va="center", fontsize=6, color="0.15", zorder=5)
    for i, (st, v) in enumerate([(a, va), (b, vb)]):
        x = i + np.random.default_rng(C.SEED).uniform(-.13, .13, len(v))
        ax.scatter(x, v, s=11, color=C.COLORS[st], linewidths=0, zorder=3)
        ax.plot([i - .25, i + .25], [np.median(v)] * 2, color="black", lw=1.2, zorder=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels([C.SHORT[a], C.SHORT[b]])
    ax.set_xlim(-.5, 1.5)
    ax.set_ylabel(f"{motif} (CLR)")
    tag = "gatekeeper" if row.gatekeeper else "near-miss"
    ax.set_title(f"{motif}  {C.SHORT[a]} vs {C.SHORT[b]}\n{phase}, {tag}, "
                 f"q = {row.q_bh_within_contrast:.1e}", fontsize=6.5)
    ax.margins(y=.1)
    if letter:
        C.panel_letter(ax, letter)


def p_phasediff(ax, letter=None):
    """Why the two phases are analysed separately."""
    d = PHDIFF.copy()
    d["abs"] = d.mean_paired_diff_E_minus_F.abs()
    d = d.sort_values("mean_paired_diff_E_minus_F")
    y = np.arange(len(d))
    col = ["#2C5985" if s else C.META for s in d.significant_q05]
    ax.hlines(y, 0, d.mean_paired_diff_E_minus_F, color=col, lw=2.2)
    ax.scatter(d.mean_paired_diff_E_minus_F, y, s=14, color=col, zorder=3, linewidths=0)
    ax.axvline(0, color="black", lw=.6)
    ax.set_yticks(y); ax.set_yticklabels(d.motif, fontsize=5.5)
    ax.set_xlabel("paired difference in CLR, Exploration $-$ Foraging")
    ax.set_title(f"{int(d.significant_q05.sum())} of 21 motifs differ between phases")
    ax.legend(handles=[Line2D([], [], color="#2C5985", lw=2.2, label="BH q < 0.05"),
                       Line2D([], [], color=C.META, lw=2.2, label="not significant")],
              loc="lower right", handletextpad=.4, borderpad=.1, labelspacing=.2)
    ax.margins(x=.12, y=.02)
    if letter:
        C.panel_letter(ax, letter)


def p_profilecorr(ax, letter=None):
    """How correlated an animal's two sessions are."""
    v = PROF.spearman_profile_E_vs_F.to_numpy()
    ax.hist(v, bins=np.linspace(-.2, 1, 25), color="#6BA3C7", edgecolor="white", lw=.4)
    ax.axvline(np.median(v), color="black", lw=1)
    ax.text(np.median(v) - .02, ax.get_ylim()[1] * .95, f"median {np.median(v):.2f}",
            ha="right", va="top", fontsize=6)
    ax.set_xlabel("within-animal Spearman, Exploration vs Foraging motif profile")
    ax.set_ylabel("animals")
    ax.set_title(f"The two phases are the same {len(v)} animals")
    if letter:
        C.panel_letter(ax, letter)


def _between_strip(ax, s, col, lo, hi, lo_lab, hi_lab, xlabel, title):
    """Five states on one scale, with the two reference extremes marked."""
    ax.axvspan(lo, hi, color="0.92", zorder=0)
    for x, lab, ha in [(lo, lo_lab, "right"), (hi, hi_lab, "left")]:
        ax.axvline(x, color="0.35", lw=.8, ls="--", zorder=1)
        ax.text(x, -.62, lab, fontsize=5.5, color="0.25", ha=ha, va="top")
    for i, st in enumerate(RAMP):
        v = s.loc[s.metabolic_state == st, col].to_numpy()
        y = i + np.random.default_rng(C.SEED + i).uniform(-.16, .16, len(v))
        ax.scatter(v, y, s=9, color=C.COLORS[st], alpha=.85, linewidths=0, zorder=3)
        ax.plot([np.median(v)] * 2, [i - .3, i + .3], color="black", lw=1.4, zorder=4)
    fed = np.median(s.loc[s.metabolic_state == "Fed", col])
    frac = (fed - lo) / (hi - lo)
    ax.annotate(f"Fed median {fed:.2f}\n{frac * 100:.0f} % of the way from\n"
                f"72 h fast to 1 week refed",
                xy=(fed, RAMP.index("Fed")), xytext=(0.60, 0.10),
                textcoords="axes fraction", fontsize=5.8, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", lw=.5, color="black"))
    ax.set_yticks(range(len(RAMP)))
    ax.set_yticklabels([FULL[s_] for s_ in RAMP], fontsize=6)
    ax.set_ylim(-.6, len(RAMP) - .4)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=6.8)


def p_fed_axis(ax, phase, letter=None):
    """Fed between the two extremes, on the fasted-anchored pseudotime axis."""
    s = SESS[SESS.phase == phase]
    med = s.groupby("metabolic_state").pseudotime_pct.median()
    r = g_perm(phase, "Fed_strictly_between_72h_and_1wk")
    _between_strip(ax, s, "pseudotime_pct", med["72hr fast"],
                   med["72hr fast + 1 week refeed"], "72 h fast ", " 1 week refed",
                   "pseudotime percentile",
                   f"{phase}\nFed is between, nearer the refed end (p = {r.p_perm:.4f})")
    ax.set_xlim(-4, 104)
    if letter:
        C.panel_letter(ax, letter, dx=-0.42)


def p_fed_proj(ax, phase, letter=None):
    """The same claim without the diffusion axis: a line in 21-motif CLR space."""
    s = PROJ[PROJ.phase == phase]
    _between_strip(ax, s, "projection_72h_to_1wk", 0.0, 1.0,
                   "72 h fast ", " 1 week refed",
                   "position along the 72 h $\\rightarrow$ 1 week refed line (CLR space)",
                   f"{phase}\nsame result without the pseudotime axis")
    ax.set_xlim(-0.55, 1.5)
    if letter:
        C.panel_letter(ax, letter, dx=-0.42)


def p_fed_permotif(ax, letter=None):
    """Per motif: where Fed sits between the two extremes, motif by motif."""
    ax.axvspan(0, 1, color="0.92", zorder=0)
    for x in (0, 1):
        ax.axvline(x, color="0.35", lw=.8, ls="--", zorder=1)
    ax.axvline(-0.28, color="0.6", lw=.6, zorder=1)
    col = {"Exploration": "#2C5985", "Foraging": "#B03A2E"}
    off = {"Exploration": -.18, "Foraging": .18}
    nd = 0
    for ph in C.PHASES:
        d = FEDM[FEDM.phase == ph].set_index("motif").loc[C.MOTIFS]
        for i, mo in enumerate(C.MOTIFS):
            r = d.loc[mo]
            y = i + off[ph]
            if r["gap_large_enough_abs_ge_0.3"]:
                ax.scatter([r.fed_position_0_is_72h_1_is_1wk], [y], s=13,
                           color=col[ph], linewidths=0, zorder=3)
            else:
                ax.scatter([-0.42], [y], s=13, marker="x", color="0.55",
                           linewidths=.8, zorder=3)
                nd += 1
    counts = {ph: (int(FEDM[(FEDM.phase == ph) & FEDM["gap_large_enough_abs_ge_0.3"]]
                       .fed_strictly_between.sum()),
                   int(FEDM[(FEDM.phase == ph) &
                            FEDM["gap_large_enough_abs_ge_0.3"]].shape[0]))
              for ph in C.PHASES}
    ax.set_yticks(range(21)); ax.set_yticklabels(C.MOTIFS, fontsize=5.5)
    ax.set_ylim(-.7, 20.7)
    ax.set_xlim(-0.56, 1.45)
    ax.set_xticks([-0.42, 0, 0.5, 1])
    ax.set_xticklabels(["gap too\nsmall", "72 h\nfast", "0.5", "1 week\nrefed"],
                       fontsize=5.5)
    ax.set_xlabel("position of the Fed mean between the two extremes")
    ax.set_title("Fed lies between in "
                 + " and ".join(f"{a}/{b} motifs ({ph})"
                                for ph, (a, b) in counts.items())
                 + f"\n{nd} motif-phase cells: gap too small to place Fed",
                 fontsize=6.3)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color=col[p_], label=p_)
                       for p_ in C.PHASES]
                      + [Line2D([], [], ls="", marker="x", color="0.55",
                                label="gap < 0.3 CLR, not placed")],
              loc="lower right", handletextpad=.3, borderpad=.2, labelspacing=.25)
    if letter:
        C.panel_letter(ax, letter, dx=-0.16)


def g_perm(phase, test):
    return PERM[(PERM.phase == phase) & (PERM.test == test)].iloc[0]


def p_rescale(ax, phase, letter=None):
    """Percentile rescaling reorders nothing (Spearman is 1.000 by construction)."""
    s = SESS[SESS.phase == phase]
    rho = stats.spearmanr(s.dpt_fasted_root, s.pseudotime_pct).statistic
    for st in RAMP:
        g = s[s.metabolic_state == st]
        ax.scatter(g.dpt_fasted_root, g.pseudotime_pct, s=11, color=C.COLORS[st],
                   linewidths=0, label=C.SHORT[st])
    ax.set_xlabel("raw diffusion pseudotime (arbitrary units)")
    ax.set_ylabel("pseudotime percentile")
    ax.set_title(f"{phase}: rescaling is monotone")
    ax.text(.97, .05, f"Spearman $\\rho$ = {rho:.3f}\n(1.000 by construction)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6)
    ax.legend(loc="upper left", handletextpad=.2, borderpad=.1, labelspacing=.2, ncol=2)
    ax.margins(.05)
    if letter:
        C.panel_letter(ax, letter)


GK_LEGEND = [Rectangle((0, 0), 1, 1, facecolor="#f2f2f2", label="not significant"),
             Rectangle((0, 0), 1, 1, facecolor="#C9DCEA", label="BH q < 0.05"),
             Rectangle((0, 0), 1, 1, facecolor="#2C5985",
                       label="gatekeeper: q < 0.05 and zero overlap between groups")]


def _cbar(fig, im, ax, label, pad=.012):
    cb = fig.colorbar(im, ax=ax, fraction=.022, pad=pad)
    cb.set_label(label, fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_linewidth(.4)
    if cb.solids is not None:
        cb.solids.set_rasterized(False)          # keep the PDF fully vector
    return cb


def p_heatmap(ax, phase, fig=None, letter=None):
    """All 21 motifs x all animals, z-scored per motif, columns grouped by state.

    Rows ordered by SEPARATION MARGIN in the Fed vs 72 h contrast - the only
    within-batch comparison in the design.  The star marks a gatekeeper of that
    same contrast; the margin is used only to order and to star, never to select.
    """
    s = CLR[CLR.phase == phase].copy()
    s["o"] = s.metabolic_state.map({st: i for i, st in enumerate(RAMP)})
    s = s.sort_values(["o", "pseudotime_pct"])
    c = CON[(CON.phase == phase) & (CON.contrast == "Fed_vs_72h")].set_index("motif")
    order = c.separation_margin_clr.sort_values(ascending=True).index.tolist()
    M = s[["clr_" + m for m in order]].to_numpy().T
    Z = (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
    im = ax.pcolormesh(np.arange(Z.shape[1] + 1), np.arange(Z.shape[0] + 1), Z,
                       cmap="RdBu_r", vmin=-2.5, vmax=2.5, rasterized=False)
    bound, pos = 0, []
    for st in RAMP:
        n = int((s.metabolic_state == st).sum())
        pos.append(bound + n / 2); bound += n
        if bound < Z.shape[1]:
            ax.axvline(bound, color="black", lw=.7)
        ax.add_patch(Rectangle((bound - n, Z.shape[0]), n, .9, facecolor=C.COLORS[st],
                               clip_on=False, lw=0))
    for x, st in zip(pos, RAMP):
        ax.text(x, Z.shape[0] + 1.3, C.SHORT[st], ha="center", va="bottom", fontsize=6)
    ngk = 0
    for i, m in enumerate(order):
        if bool(c.loc[m, "gatekeeper"]):
            ax.text(-1.2, i + .5, "*", ha="center", va="center", fontsize=9)
            ngk += 1
    ax.set_yticks(np.arange(len(order)) + .5)
    ax.set_yticklabels(order, fontsize=5.5)
    ax.set_xticks([])
    ax.set_xlabel(f"{Z.shape[1]} animals, grouped by state then sorted by pseudotime")
    ax.set_ylabel("motifs, ordered by Fed-vs-72 h separation margin", fontsize=6.5)
    ax.set_title(f"{phase}: {ngk} of 21 motifs are Fed-vs-72 h gatekeepers (*)", pad=26)
    ax.set_ylim(0, Z.shape[0])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if fig is not None:
        _cbar(fig, im, ax, "z-score within motif")
    if letter:
        C.panel_letter(ax, letter, dx=-0.09)


def p_gkmatrix(ax, phase, letter=None, show_legend=True):
    """All 21 motifs x all 10 pairwise contrasts: where a motif classifies an animal."""
    cons = [f"{C.SHORT[a]}_vs_{C.SHORT[b]}" for a, b in C.PAIRS]
    c = CON[CON.phase == phase]
    rows = C.MOTIFS[::-1]                         # mm_0 at the top of the panel
    G = np.zeros((21, 10)); S = np.zeros((21, 10))
    for j, cn in enumerate(cons):
        d = c[c.contrast == cn].set_index("motif").loc[rows]
        G[:, j] = d.gatekeeper.to_numpy()
        S[:, j] = d.significant_q05.to_numpy()
    disp = S + G                                   # 0 none, 1 significant, 2 gatekeeper
    ax.pcolormesh(np.arange(11), np.arange(22), disp, cmap=mpl.colors.ListedColormap(
        ["#f2f2f2", "#C9DCEA", "#2C5985"]), vmin=-.5, vmax=2.5, edgecolors="white",
        linewidth=.4, rasterized=False)
    for i in range(21):
        for j in range(10):
            if G[i, j]:
                ax.text(j + .5, i + .5, "*", ha="center", va="center", color="white",
                        fontsize=8)
    for j, cn in enumerate(cons):
        ax.text(j + .5, 21.4, f"{int(G[:, j].sum())}", ha="center", va="bottom",
                fontsize=6, fontweight="bold")
    ax.text(-0.3, 21.35, "gatekeepers:", ha="right", va="bottom", fontsize=6)
    ax.set_xticks(np.arange(10) + .5)
    ax.set_xticklabels([c_.replace("_vs_", " vs ") for c_ in cons], rotation=55,
                       ha="right", fontsize=5.5)
    ax.set_yticks(np.arange(21) + .5); ax.set_yticklabels(rows, fontsize=5.5)
    ax.set_ylim(0, 21)
    ax.set_title(f"{phase}: {int(G.sum())} gatekeepers, "
                 f"{int(S.sum())} of 210 tests significant", pad=14)
    if show_legend:
        ax.legend(handles=GK_LEGEND, loc="upper left", bbox_to_anchor=(0, -.30),
                  ncol=1, handlelength=1, handletextpad=.4)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if letter:
        C.panel_letter(ax, letter, dx=-0.13)


def p_transitions(ax_strip, ax_heat, phase, fig=None, letter=None):
    """Both transitions on one pseudotime axis: state strip over a binned heatmap.

    Rows are grouped into labelled onset-class blocks separated by rules.
    """
    s = CLR[CLR.phase == phase].sort_values("pseudotime_pct")
    nb = 16
    edges = np.linspace(0, 100, nb + 1)
    b = np.clip(np.digitize(s.pseudotime_pct, edges) - 1, 0, nb - 1)
    o = ONSET[ONSET.phase == phase].set_index("motif")
    blocks = [("early", "changed by 24 h"), ("transient", "changed at 24 h only"),
              ("late", "changed only by 72 h"), ("unchanged", "no fasting change")]
    rows, seps, labels = [], [], []
    for cls, lab in blocks:
        ms = o.index[o.onset_class == cls].tolist()
        if not ms:
            continue
        ms = sorted(ms, key=lambda m: -abs(o.loc[m, "g_72h_vs_Fed"]))
        rows += ms
        seps.append(len(rows)); labels.append((len(rows) - len(ms) / 2, f"{lab} ({len(ms)})"))
    M = np.full((len(rows), nb), np.nan)
    for i, m in enumerate(rows):
        v = s["clr_" + m].to_numpy()
        for j in range(nb):
            k = b == j
            if k.sum():
                M[i, j] = v[k].mean()
    Z = (M - np.nanmean(M, 1, keepdims=True)) / np.nanstd(M, 1, keepdims=True)
    im = ax_heat.pcolormesh(edges, np.arange(len(rows) + 1), Z, cmap="RdBu_r",
                            vmin=-2, vmax=2, rasterized=False)
    for y in seps[:-1]:
        ax_heat.axhline(y, color="black", lw=1.1)
    for y, lab in labels:
        ax_heat.text(101.5, y, lab, va="center", ha="left", fontsize=5.5)
    ax_heat.set_yticks(np.arange(len(rows)) + .5)
    ax_heat.set_yticklabels(rows, fontsize=5.5)
    ax_heat.set_xlabel("pseudotime percentile (0 = most fasted-like)")
    ax_heat.set_ylim(0, len(rows))
    for sp in ax_heat.spines.values():
        sp.set_visible(False)

    for j in range(nb):
        k = b == j
        if not k.sum():
            continue
        y0 = 0
        for st in RAMP:
            h = (s.metabolic_state[k] == st).sum() / k.sum()
            ax_strip.add_patch(Rectangle((edges[j], y0), edges[j + 1] - edges[j], h,
                                         facecolor=C.COLORS[st], lw=0))
            y0 += h
    ax_strip.set_xlim(0, 100); ax_strip.set_ylim(0, 1)
    ax_strip.set_xticks([]); ax_strip.set_yticks([])
    ax_strip.set_title(f"{phase}: fasting out and refeeding back, on one axis")
    for sp in ax_strip.spines.values():
        sp.set_visible(False)
    if fig is not None:
        _cbar(fig, im, ax_heat, "z-score across bins", pad=.28)
    if letter:
        C.panel_letter(ax_strip, letter, dx=-0.11)


def p_step(ax, phase, a, b, ntop=8, letter=None):
    """One sequential step.  The change ALONG THE ARROW is minus the stored A_vs_B."""
    cn = f"{C.SHORT[a]}_vs_{C.SHORT[b]}"
    d = CON[(CON.phase == phase) & (CON.contrast == cn)].copy()
    d["g_along_arrow"] = -d.hedges_g                 # A -> B, not A - B
    d["delta_along_arrow"] = -d.diff_clr_A_minus_B
    d = d.reindex(d.g_along_arrow.abs().sort_values(ascending=False).index)[:ntop]
    d = d.sort_values("g_along_arrow")
    y = np.arange(len(d))
    col = ["#2C5985" if s_ else C.META for s_ in d.significant_q05]
    ax.hlines(y, 0, d.g_along_arrow, color=col, lw=2.2)
    ax.scatter(d.g_along_arrow, y, s=14, color=col, zorder=3, linewidths=0)
    ax.axvline(0, color="black", lw=.6)
    pad = .07 * max(1e-9, d.g_along_arrow.abs().max())
    for yy, (_, r) in zip(y, d.iterrows()):
        ha, dx = ("left", pad) if r.g_along_arrow >= 0 else ("right", -pad)
        ax.text(r.g_along_arrow + dx, yy, f"{r.delta_along_arrow:+.2f}", va="center",
                ha=ha, fontsize=5.5, color="0.2")
    ax.set_yticks(y); ax.set_yticklabels(d.motif, fontsize=5.5)
    ax.set_xlabel(f"Hedges' g along {C.SHORT[a]} $\\rightarrow$ {C.SHORT[b]}")
    nsig = int(CON[(CON.phase == phase) & (CON.contrast == cn)].significant_q05.sum())
    ax.set_title(f"{C.SHORT[a]} $\\rightarrow$ {C.SHORT[b]} ({phase})\n"
                 f"top {len(d)} by |g|; {nsig} of 21 significant", fontsize=6.5)
    ax.margins(x=.30, y=.06)
    if letter:
        C.panel_letter(ax, letter)


# ------------------------------------------------------------- save helpers ---
MANIFEST = []


def save(fig, stem, folder):
    png = os.path.join(folder, stem + ".png")
    pdf = os.path.join(folder, stem + ".pdf")
    fig.savefig(png)
    fig.savefig(pdf)
    plt.close(fig)
    MANIFEST.append({"file": os.path.relpath(pdf, C.OUT), **verify_vector(pdf)})
    return png


def verify_vector(pdf):
    """True-vector check: live text objects present, zero embedded raster images."""
    raw = open(pdf, "rb").read()
    n_img = raw.count(b"/Subtype /Image") + raw.count(b"/Subtype/Image")
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(pdf)
    n_text = sum(len(doc[i].get_textpage().get_text_bounded()) for i in range(len(doc)))
    doc.close()
    return {"embedded_raster_images": n_img, "extractable_text_chars": n_text,
            "true_vector": bool(n_img == 0 and n_text > 0)}


def standalone(fn, stem, size, **kw):
    fig, ax = plt.subplots(figsize=size)
    kw2 = dict(kw)
    if "fig" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
        kw2["fig"] = fig
    fn(ax, **kw2)
    save(fig, stem, C.PAN)


# ------------------------------------------------------------------ figures ---
def fig1():
    fig = plt.figure(figsize=(9.2, 6.0))
    gs = fig.add_gridspec(2, 2, hspace=.42, wspace=.28)
    p_traj(fig.add_subplot(gs[0, 0]), "Exploration", "a")
    p_traj(fig.add_subplot(gs[0, 1]), "Foraging", "b")
    p_latency(fig.add_subplot(gs[1, 0]), "Exploration", "c")
    p_latency(fig.add_subplot(gs[1, 1]), "Foraging", "d")
    save(fig, "fig1_trajectory_per_phase", C.FIG)
    for ph, L in [("Exploration", "a"), ("Foraging", "b")]:
        standalone(p_traj, f"fig1{L}_trajectory_{ph}", (4.6, 2.7), phase=ph)
    for ph, L in [("Exploration", "c"), ("Foraging", "d")]:
        standalone(p_latency, f"fig1{L}_latency_{ph}", (3.6, 2.7), phase=ph)


def fig2():
    fig = plt.figure(figsize=(10.5, 3.3))
    gs = fig.add_gridspec(1, 3, wspace=.34)
    p_onset(fig.add_subplot(gs[0]), "Exploration", "a")
    p_onset(fig.add_subplot(gs[1]), "Foraging", "b")
    p_crossphase(fig.add_subplot(gs[2]), "c")
    save(fig, "fig2_motif_onset", C.FIG)
    for ph, L in [("Exploration", "a"), ("Foraging", "b")]:
        standalone(p_onset, f"fig2{L}_onset_{ph}", (3.4, 3.1), phase=ph)
    standalone(p_crossphase, "fig2c_cross_phase_agreement", (3.4, 3.1))


def fig3():
    """Gatekeepers and near-misses of the two headline contrasts, both phases."""
    sel = CON[(CON.contrast.isin(["Fed_vs_72h", "72h_vs_+1wk"])) &
              (CON.gatekeeper | CON.near_miss)].copy()
    sel["ord"] = (~sel.gatekeeper).astype(int)
    sel = sel.sort_values(["phase", "contrast", "ord", "separation_margin_clr"],
                          ascending=[True, True, True, False])
    n = len(sel)
    ncol = 5
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.05 * ncol, 2.5 * nrow))
    axes = np.atleast_1d(axes).ravel()
    letters = "abcdefghijklmnopqrstuvwxyz"
    for k, (_, r) in enumerate(sel.iterrows()):
        p_sep(axes[k], r.phase, r.contrast, r.motif, letter=letters[k])
        standalone(p_sep, f"fig3{letters[k]}_sep_{r.phase}_{r.contrast}_{r.motif}",
                   (2.1, 2.5), phase=r.phase, contrast=r.contrast, motif=r.motif)
    for ax in axes[n:]:
        ax.axis("off")
    ngk = int(sel.gatekeeper.sum())
    fig.suptitle(f"Single-animal separation: {ngk} gatekeepers and {n - ngk} near-misses "
                 f"in the Fed-vs-72 h and 72 h-vs-+1 wk contrasts", fontsize=8, x=.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, .97))
    save(fig, "fig3_gatekeeper_separation", C.FIG)


def fig4():
    fig = plt.figure(figsize=(8.4, 3.6))
    gs = fig.add_gridspec(1, 2, wspace=.3, width_ratios=[1.25, 1])
    p_phasediff(fig.add_subplot(gs[0]), "a")
    p_profilecorr(fig.add_subplot(gs[1]), "b")
    save(fig, "fig4_phase_difference", C.FIG)
    standalone(p_phasediff, "fig4a_phase_difference", (4.4, 3.4))
    standalone(p_profilecorr, "fig4b_within_animal_correlation", (3.6, 3.0))


def fig5():
    """Fed is intermediate between the 72 h-fasted and 1-week-refed extremes."""
    fig = plt.figure(figsize=(11.6, 6.0))
    gs = fig.add_gridspec(2, 3, wspace=.72, hspace=.72, width_ratios=[1, 1, .85])
    p_fed_axis(fig.add_subplot(gs[0, 0]), "Exploration", "a")
    p_fed_axis(fig.add_subplot(gs[0, 1]), "Foraging", "b")
    p_fed_proj(fig.add_subplot(gs[1, 0]), "Exploration", "c")
    p_fed_proj(fig.add_subplot(gs[1, 1]), "Foraging", "d")
    p_fed_permotif(fig.add_subplot(gs[:, 2]), "e")
    save(fig, "fig5_fed_is_intermediate", C.FIG)
    for ph, L in [("Exploration", "a"), ("Foraging", "b")]:
        standalone(p_fed_axis, f"fig5{L}_fed_on_axis_{ph}", (4.0, 2.7), phase=ph)
    for ph, L in [("Exploration", "c"), ("Foraging", "d")]:
        standalone(p_fed_proj, f"fig5{L}_fed_in_motif_space_{ph}", (4.0, 2.7), phase=ph)
    standalone(p_fed_permotif, "fig5e_fed_position_per_motif", (3.9, 5.0))


def fig10():
    fig = plt.figure(figsize=(7.4, 3.2))
    gs = fig.add_gridspec(1, 2, wspace=.3)
    p_rescale(fig.add_subplot(gs[0]), "Exploration", "a")
    p_rescale(fig.add_subplot(gs[1]), "Foraging", "b")
    save(fig, "fig10_percentile_rescaling", C.FIG)
    for ph, L in [("Exploration", "a"), ("Foraging", "b")]:
        standalone(p_rescale, f"fig10{L}_rescaling_{ph}", (3.5, 3.0), phase=ph)


def fig6():
    fig = plt.figure(figsize=(12.0, 4.3))
    gs = fig.add_gridspec(1, 2, wspace=.30)
    p_heatmap(fig.add_subplot(gs[0]), "Exploration", fig=fig, letter="a")
    p_heatmap(fig.add_subplot(gs[1]), "Foraging", fig=fig, letter="b")
    save(fig, "fig6_gatekeeper_heatmap", C.FIG)
    for ph, L in [("Exploration", "a"), ("Foraging", "b")]:
        standalone(p_heatmap, f"fig6{L}_heatmap_{ph}", (6.2, 4.1), phase=ph)


def fig7():
    fig = plt.figure(figsize=(9.6, 5.0))
    gs = fig.add_gridspec(1, 2, wspace=.34)
    p_gkmatrix(fig.add_subplot(gs[0]), "Exploration", "a", show_legend=False)
    p_gkmatrix(fig.add_subplot(gs[1]), "Foraging", "b", show_legend=False)
    fig.legend(handles=GK_LEGEND, loc="lower center", ncol=3, handlelength=1,
               handletextpad=.4, columnspacing=1.4, bbox_to_anchor=(.5, -.09))
    save(fig, "fig7_contrast_matrix", C.FIG)
    for ph, L in [("Exploration", "a"), ("Foraging", "b")]:
        standalone(p_gkmatrix, f"fig7{L}_contrast_matrix_{ph}", (5.0, 5.0), phase=ph)


def fig8():
    fig = plt.figure(figsize=(11.0, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 9], hspace=.06, wspace=.30)
    p_transitions(fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), "Exploration",
                  fig=fig, letter="a")
    p_transitions(fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]), "Foraging",
                  fig=fig, letter="b")
    save(fig, "fig8_transitions_on_axis", C.FIG)
    for ph, L in [("Exploration", "a"), ("Foraging", "b")]:
        f2 = plt.figure(figsize=(5.6, 4.4))
        g2 = f2.add_gridspec(2, 1, height_ratios=[1, 9], hspace=.06)
        p_transitions(f2.add_subplot(g2[0]), f2.add_subplot(g2[1]), ph, fig=f2)
        save(f2, f"fig8{L}_transitions_{ph}", C.PAN)


def fig9():
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.4))
    letters = "abcdefgh"
    k = 0
    for i, phase in enumerate(C.PHASES):
        for j, (a, b) in enumerate(C.STEPS):
            p_step(axes[i, j], phase, a, b, letter=letters[k])
            standalone(p_step, f"fig9{letters[k]}_step_{phase}_{C.SHORT[a]}_to_{C.SHORT[b]}",
                       (2.8, 2.7), phase=phase, a=a, b=b)
            k += 1
    fig.tight_layout()
    save(fig, "fig9_sequential_steps", C.FIG)


def main():
    for f in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]:
        f()
        print("done", f.__name__)
    man = pd.DataFrame(MANIFEST)
    man.to_csv(os.path.join(C.TAB, "figure_vector_check.csv"), index=False)
    bad = man[~man.true_vector]
    print(f"{len(man)} PDFs written; true-vector: {int(man.true_vector.sum())}")
    if len(bad):
        print("NOT VECTOR:\n", bad.to_string(index=False))


if __name__ == "__main__":
    main()
