"""Shared loading / transform / convention code for the fasted-anchored by-phase analysis.

Conventions fixed here and used by every downstream script:
  * composition   = motif frames / total LABELLED frames (mm_-1 excluded)
  * CLR           = centred log-ratio, pseudocount = one frame as a fraction of the
                    median session's labelled frame count
  * pseudotime    = diffusion pseudotime rooted at the FASTED extreme, percentile
                    rescaled so 0 = most fasted-like, 100 = most fed-like
  * unit of inference = the animal (within a phase, one session == one animal)
"""
import os
import numpy as np
import pandas as pd

# --- paths -------------------------------------------------------------------
# Portable by default: OUT is the package directory that contains this scripts/
# folder, and DATA is the input CSV sitting beside it.  Both can be overridden
# with environment variables so the pipeline runs from any checkout:
#     FFR_DATA=/path/to/motif_counts_per_session_94mice.csv
#     FFR_OUT=/path/to/output_directory
_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("FFR_OUT") or os.path.dirname(_HERE)
BASE = os.path.dirname(OUT)
DATA = os.environ.get("FFR_DATA") or os.path.join(
    BASE, "motif_counts_per_session_94mice.csv")
TAB = os.path.join(OUT, "tables")
FIG = os.path.join(OUT, "figures")
PAN = os.path.join(FIG, "panels")
REP = os.path.join(OUT, "reports")

for _d in (TAB, FIG, PAN, REP):
    os.makedirs(_d, exist_ok=True)

MOTIFS = [f"mm_{i}" for i in range(21)]
UNASSIGNED = "mm_-1"
PHASES = ["Exploration", "Foraging"]

# calendar order of the paradigm (used only for sequential-step contrasts)
STATES_TIME = ["Fed", "24hr fast", "72hr fast",
               "72hr fast + 12hr refeed", "72hr fast + 1 week refeed"]
# Ordered fasted-like -> fed-like ramp (colour convention; NOT calendar order).
# States are ordered by their OBSERVED median pseudotime, which places both
# refeeding groups above Fed.  Only the +1 week position above Fed is supported by
# test (permutation p = 0.007 Exploration / 0.013 Foraging, both surviving
# leave-one-animal-out); the +12 h position above Fed is NOT established
# (p = 0.049 Exploration, failing leave-one-out; p = 0.241 Foraging).  The order
# here is descriptive of the medians and must not be read as a tested ordering.
STATES_RAMP = ["72hr fast", "24hr fast", "Fed",
               "72hr fast + 12hr refeed", "72hr fast + 1 week refeed"]
COLORS = {"72hr fast": "#B03A2E", "24hr fast": "#E08B3C",
          "72hr fast + 12hr refeed": "#E8C468",
          "72hr fast + 1 week refeed": "#6BA3C7", "Fed": "#2C5985"}
META = "#6b6b6b"          # neutral grey for non-data ink
SHORT = {"Fed": "Fed", "24hr fast": "24h", "72hr fast": "72h",
         "72hr fast + 12hr refeed": "+12h", "72hr fast + 1 week refeed": "+1wk"}

# the fasting arm, ordered fed -> fasted
FASTING_ARM = ["Fed", "24hr fast", "72hr fast"]
# the four sequential steps in real time
STEPS = [("Fed", "24hr fast"), ("24hr fast", "72hr fast"),
         ("72hr fast", "72hr fast + 12hr refeed"),
         ("72hr fast + 12hr refeed", "72hr fast + 1 week refeed")]
# all 10 unordered pairs, stored as A_vs_B = mean(A) - mean(B)
PAIRS = [(a, b) for i, a in enumerate(STATES_TIME) for b in STATES_TIME[i + 1:]]

SEED = 0


def load():
    """Load the session table, add composition / CLR / QC columns. No rows dropped."""
    if not os.path.exists(DATA):
        raise FileNotFoundError(
            f"input CSV not found at {DATA!r}. Set FFR_DATA to its location.")
    df = pd.read_csv(DATA)
    df["latency_to_emerge"] = pd.to_numeric(df["latency_to_emerge"], errors="coerce")
    allmm = [UNASSIGNED] + MOTIFS
    total = df[allmm].sum(axis=1)
    labelled = df[MOTIFS].sum(axis=1)
    df["total_frames_mm"] = total
    df["labelled_frames"] = labelled
    df["unassigned_frac"] = df[UNASSIGNED] / total
    comp = df[MOTIFS].to_numpy(float) / labelled.to_numpy(float)[:, None]
    for j, m in enumerate(MOTIFS):
        df["comp_" + m] = comp[:, j]
    pseudo = 1.0 / float(np.median(labelled))          # one frame / median session
    df.attrs["pseudocount"] = pseudo
    clr = clr_transform(comp, pseudo)
    for j, m in enumerate(MOTIFS):
        df["clr_" + m] = clr[:, j]
    return df


def clr_transform(comp, pseudo):
    """Centred log-ratio of a composition matrix (rows = sessions)."""
    x = comp + pseudo
    x = x / x.sum(axis=1, keepdims=True)
    lg = np.log(x)
    return lg - lg.mean(axis=1, keepdims=True)


def clr_cols():
    return ["clr_" + m for m in MOTIFS]


def fdr_bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = p.size
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


def hedges_g(a, b):
    """Hedges' g for mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = a.size, b.size
    sp2 = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    if sp2 <= 0:
        return 0.0
    d = (a.mean() - b.mean()) / np.sqrt(sp2)
    J = 1 - 3 / (4 * (na + nb) - 9)
    return d * J


def separation(a, b):
    """Separation margin and overlap count for two groups of animal-level values.

    margin > 0  <=> the two groups do not overlap at all (a single animal's value
    classifies it).  margin is signed: positive = clean gap, negative = the size of
    the overlapping range.  overlap_n = animals lying inside the overlap interval.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.mean() >= b.mean():
        hi, lo = a, b
    else:
        hi, lo = b, a
    margin = hi.min() - lo.max()
    if margin > 0:
        return margin, 0
    lo_b, hi_b = hi.min(), lo.max()
    n = int(((a >= lo_b) & (a <= hi_b)).sum() + ((b >= lo_b) & (b <= hi_b)).sum())
    return margin, n


def apply_figure_style(frame="open", sizes=(8, 7, 6)):
    """Publication rcParams: role-mapped size ladder, outward ticks, Type-42 fonts
    (live, editable text in the PDF), frameless legends, 300 dpi."""
    import matplotlib as mpl
    base, secondary, tick = sizes
    boxed = frame == "boxed"
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.size": base,
        "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": secondary,
        "xtick.labelsize": tick, "ytick.labelsize": tick,
        "axes.linewidth": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": boxed, "axes.spines.right": boxed,
        "axes.spines.left": True, "axes.spines.bottom": True,
        "axes.grid": False, "legend.frameon": False,
        "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
        "axes.titleweight": "normal", "axes.titlelocation": "left",
        "lines.linewidth": 1.2, "patch.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "pdf.compression": 6,
    })


def panel_letter(ax, letter, dx=-0.18, dy=1.02, fontsize=None):
    import matplotlib.pyplot as plt
    if fontsize is None:
        fontsize = plt.rcParams.get("font.size", 8) + 1
    ax.text(dx, dy, letter.lower(), transform=ax.transAxes,
            fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


def pfloor(p, n_perm):
    """Format a permutation p-value, never claiming more precision than the shuffles."""
    floor = 1.0 / (n_perm + 1)
    if p <= floor + 1e-12:
        return f"<={floor:.4g} (no shuffle out of {n_perm:,} matched)"
    return f"{p:.4g}"


# ----------------------------------------------------------- markdown -> PDF ---
def md_to_pdf(md, path, title):
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos
    import re

    # merge hard-wrapped paragraph lines: a blank line or a markup line breaks a block
    lines, buf, blocks, fence = md.split("\n"), [], [], False
    for ln in lines:
        if ln.strip().startswith("```"):
            if buf:
                blocks.append(" ".join(buf)); buf = []
            fence = not fence
            blocks.append(("FENCE_ON" if fence else "FENCE_OFF"))
            continue
        if fence:
            blocks.append(("CODE", ln)); continue
        if not ln.strip():
            if buf:
                blocks.append(" ".join(buf)); buf = []
            blocks.append(""); continue
        if ln.lstrip().startswith(("#", "-", "|", ">")):
            if buf:
                blocks.append(" ".join(buf)); buf = []
            blocks.append(ln); continue
        buf.append(ln.strip())
    if buf:
        blocks.append(" ".join(buf))

    def clean(s):
        s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
        s = re.sub(r"\*(.+?)\*", r"\1", s)
        s = re.sub(r"`(.+?)`", r"\1", s)
        s = s.replace("\u2212", "-")
        s = s.replace("—", "-").replace("–", "-").replace("→", "->")
        s = s.replace("×", "x").replace("≤", "<=").replace("≥", ">=")
        s = s.replace("’", "'").replace("“", '"').replace("”", '"')
        s = s.replace("ρ", "rho").replace("§", "S").replace("…", "...")
        return s.encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(True, margin=15)
    pdf.set_margins(16, 15, 16)
    pdf.add_page()
    pdf.set_title(title)
    W = pdf.w - pdf.l_margin - pdf.r_margin
    incode = False
    for b in blocks:
        if b == "FENCE_ON":
            incode = True; continue
        if b == "FENCE_OFF":
            incode = False; pdf.ln(2); continue
        if isinstance(b, tuple):
            pdf.set_font("Courier", size=7.5)
            pdf.multi_cell(W, 3.6, clean(b[1]) or " ",
                           new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            continue
        if b == "":
            pdf.ln(2.2); continue
        if b.startswith("#"):
            lvl = len(b) - len(b.lstrip("#"))
            pdf.ln(2.5 if lvl > 1 else 1)
            pdf.set_font("Helvetica", "B", {1: 15, 2: 11.5, 3: 9.8}.get(lvl, 9.5))
            pdf.multi_cell(W, 6 if lvl == 1 else 5, clean(b.lstrip("# ")),
                           new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(1)
            continue
        if b.lstrip().startswith("|"):
            cells = [clean(c.strip()) for c in b.strip().strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            pdf.set_font("Helvetica", size=6.4)
            cw = W / max(1, len(cells))
            hs = [max(1, len(pdf.multi_cell(cw, 3.1, c, dry_run=True, output="LINES")))
                  for c in cells]
            h = max(hs) * 3.1
            if pdf.get_y() + h > pdf.h - 15:
                pdf.add_page()
            x0, y0 = pdf.get_x(), pdf.get_y()
            for i, c in enumerate(cells):
                pdf.set_xy(x0 + i * cw, y0)
                pdf.multi_cell(cw, 3.1, c, border=1, align="L", max_line_height=3.1)
            pdf.set_xy(x0, y0 + h)
            continue
        if b.lstrip().startswith(">"):
            pdf.set_font("Helvetica", "I", 8.3)
            pdf.multi_cell(W, 4.1, clean(b.lstrip("> ")) or " ",
                           new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            continue
        if b.lstrip().startswith("-"):
            pdf.set_font("Helvetica", size=8.6)
            pdf.multi_cell(W, 4.3, "  - " + clean(b.lstrip("- ")),
                           new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            continue
        pdf.set_font("Helvetica", size=8.6)
        pdf.multi_cell(W, 4.3, clean(b), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.output(path)


# ---------------------------------------------------------- markdown -> DOCX ---
def md_to_docx(md, path, title, placeholder=None, double_space=True,
               font="Times New Roman", size_pt=12, line_numbers=True):
    """Render the markdown of a manuscript section to an editable .docx.

    Manuscript defaults: Times New Roman 12 pt, double spaced, continuous line
    numbers for reviewers.  Inline **bold**, *italic* and `code` are converted to
    real runs rather than left as literal markup, and any `placeholder` string is
    highlighted yellow so the authors can find what still needs completing.
    """
    import re
    from docx import Document
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_LINE_SPACING
    from docx.enum.text import WD_COLOR_INDEX
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = font
    st.font.size = Pt(size_pt)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), font)
    pf = st.paragraph_format
    pf.line_spacing_rule = (WD_LINE_SPACING.DOUBLE if double_space
                            else WD_LINE_SPACING.SINGLE)
    pf.space_after = Pt(0)
    doc.core_properties.title = title

    if line_numbers:                       # continuous line numbering for review
        sect = doc.sections[0]
        ln = OxmlElement("w:lnNumType")
        ln.set(qn("w:countBy"), "1")
        ln.set(qn("w:restart"), "continuous")
        ln.set(qn("w:distance"), "360")
        sect._sectPr.append(ln)

    def add_runs(par, text):
        """Split on **bold**, *italic* and `code`, emitting formatted runs."""
        for tok in re.split(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)", text):
            if not tok:
                continue
            if tok.startswith("**") and tok.endswith("**"):
                par.add_run(tok[2:-2]).bold = True
            elif tok.startswith("*") and tok.endswith("*"):
                par.add_run(tok[1:-1]).italic = True
            elif tok.startswith("`") and tok.endswith("`"):
                r = par.add_run(tok[1:-1])
                r.font.name = "Courier New"
                r.font.size = Pt(size_pt - 1.5)
            elif placeholder and placeholder in tok:
                for i, piece in enumerate(tok.split(placeholder)):
                    if i:
                        hr = par.add_run(placeholder)
                        hr.bold = True
                        hr.font.highlight_color = WD_COLOR_INDEX.YELLOW
                    if piece:
                        par.add_run(piece)
            else:
                par.add_run(tok)

    # merge hard-wrapped paragraph lines, as for the PDF renderer
    blocks, buf = [], []
    for ln_ in md.split("\n"):
        if not ln_.strip():
            if buf:
                blocks.append(" ".join(buf)); buf = []
            continue
        if ln_.lstrip().startswith(("#", "-", "|", ">")):
            if buf:
                blocks.append(" ".join(buf)); buf = []
            blocks.append(ln_); continue
        buf.append(ln_.strip())
    if buf:
        blocks.append(" ".join(buf))

    for b in blocks:
        if b.startswith("#"):
            lvl = len(b) - len(b.lstrip("#"))
            h = doc.add_heading(level=min(lvl, 4))
            h.paragraph_format.space_before = Pt(12)
            h.paragraph_format.space_after = Pt(6)
            r = h.add_run(b.lstrip("# "))
            r.font.name = font
            r.font.size = Pt(size_pt + (2 if lvl == 1 else 0))
            r.font.color.rgb = RGBColor(0, 0, 0)
            r.bold = True
        elif b.lstrip().startswith("-"):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.line_spacing_rule = pf.line_spacing_rule
            add_runs(p, b.lstrip("- "))
        else:
            p = doc.add_paragraph()
            add_runs(p, b)
    doc.save(path)
