"""02 - motif-level analyses, run independently per phase.

All 10 pairwise state contrasts x 21 motifs x 2 phases = 420 tests.
Sign convention: a contrast stored as A_vs_B holds mean(A) - mean(B) in CLR units,
with A the state that comes EARLIER in the calendar order of the paradigm.  For a
sequential step the change ALONG THE ARROW is therefore MINUS the stored value.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from scipy import stats

import common as C


def contrast_name(a, b):
    return f"{C.SHORT[a]}_vs_{C.SHORT[b]}"


def main():
    df = C.load()
    sess = pd.read_csv(os.path.join(C.TAB, "session_pseudotime.csv"))
    key = ["animal_id", "phase"]
    df = df.merge(sess[key + ["pseudotime_pct"]], on=key, how="left")
    assert df["pseudotime_pct"].notna().all()

    # ------------------------------------------------ per-session CLR table ---
    cols = key + ["metabolic_state", "pseudotime_pct", "unassigned_frac"]
    long = df[cols + C.clr_cols() + ["comp_" + m for m in C.MOTIFS]]
    long.to_csv(os.path.join(C.TAB, "session_motif_clr.csv"), index=False)

    # ------------------------------------------------- all 10 x 21 contrasts ---
    rows = []
    for phase in C.PHASES:
        sub = df[df.phase == phase]
        for a, b in C.PAIRS:
            A = sub[sub.metabolic_state == a]
            B = sub[sub.metabolic_state == b]
            block = []
            for m in C.MOTIFS:
                va, vb = A["clr_" + m].to_numpy(), B["clr_" + m].to_numpy()
                ra, rb = A["comp_" + m].to_numpy() * 100, B["comp_" + m].to_numpy() * 100
                p = stats.mannwhitneyu(va, vb, alternative="two-sided").pvalue
                margin, nov = C.separation(va, vb)
                d_clr = va.mean() - vb.mean()
                d_raw = ra.mean() - rb.mean()
                block.append({
                    "phase": phase, "contrast": contrast_name(a, b),
                    "state_A": a, "state_B": b, "motif": m,
                    "n_A": len(va), "n_B": len(vb),
                    "mean_clr_A": va.mean(), "mean_clr_B": vb.mean(),
                    "diff_clr_A_minus_B": d_clr,
                    "hedges_g": C.hedges_g(va, vb),
                    "mean_pct_frames_A": ra.mean(), "mean_pct_frames_B": rb.mean(),
                    "diff_pct_frames_A_minus_B": d_raw,
                    "sign_conflict_raw_vs_clr": bool(np.sign(d_clr) != np.sign(d_raw)
                                                     and abs(d_clr) > 1e-9),
                    "p_mannwhitney": p,
                    "separation_margin_clr": margin, "n_overlapping_animals": nov,
                })
            q = C.fdr_bh([r["p_mannwhitney"] for r in block])
            for r, qq in zip(block, q):
                r["q_bh_within_contrast"] = qq
                r["significant_q05"] = bool(qq < 0.05)
                r["gatekeeper"] = bool(qq < 0.05 and r["separation_margin_clr"] > 0)
                r["near_miss"] = bool(qq < 0.05 and r["separation_margin_clr"] <= 0
                                      and r["n_overlapping_animals"] <= 3)
            rows += block
    con = pd.DataFrame(rows)
    con.to_csv(os.path.join(C.TAB, "all_contrasts_motifs.csv"), index=False)

    # gatekeeper matrix: one row per motif per phase, one column per contrast
    gk = con.pivot_table(index=["phase", "motif"], columns="contrast",
                         values="gatekeeper", aggfunc="first")
    gk = gk.reindex(columns=[contrast_name(a, b) for a, b in C.PAIRS]).reset_index()
    gk.to_csv(os.path.join(C.TAB, "gatekeeper_matrix.csv"), index=False)

    # ------------------------------------------------------------- onset ---
    onset = []
    for phase in C.PHASES:
        c = con[con.phase == phase].set_index(["contrast", "motif"])
        n24, n72 = contrast_name("Fed", "24hr fast"), contrast_name("Fed", "72hr fast")
        for m in C.MOTIFS:
            r24, r72 = c.loc[(n24, m)], c.loc[(n72, m)]
            # change FROM Fed TO the fasted state = minus the stored Fed_vs_X value
            d24, d72 = -r24["diff_clr_A_minus_B"], -r72["diff_clr_A_minus_B"]
            s24 = bool(r24["significant_q05"]); s72 = bool(r72["significant_q05"])
            if s24 and s72:
                cls = "early" if np.sign(d24) == np.sign(d72) else "early_sign_flip"
            elif s72:
                cls = "late"
            elif s24:
                cls = "transient"
            else:
                cls = "unchanged"
            frac = d24 / d72 if abs(d72) > 1e-9 else np.nan
            onset.append({
                "phase": phase, "motif": m,
                "delta_clr_24h_minus_Fed": d24, "delta_clr_72h_minus_Fed": d72,
                "q_24h_vs_Fed": r24["q_bh_within_contrast"],
                "q_72h_vs_Fed": r72["q_bh_within_contrast"],
                "sig_24h": s24, "sig_72h": s72,
                "g_24h_vs_Fed": -r24["hedges_g"], "g_72h_vs_Fed": -r72["hedges_g"],
                "fraction_of_72h_change_present_at_24h": frac,
                "onset_class": cls,
            })
    onset = pd.DataFrame(onset)

    # descriptive-only: where the motif switches ALONG the pseudotime axis.
    # Circular - the axis is built from these same 21 motifs - never used for onset.
    sw = []
    for phase in C.PHASES:
        s = df[df.phase == phase].sort_values("pseudotime_pct")
        pct = s["pseudotime_pct"].to_numpy()
        for m in C.MOTIFS:
            v = pd.Series(s["clr_" + m].to_numpy()).rolling(15, center=True,
                                                            min_periods=5).mean().to_numpy()
            lo, hi = np.nanmean(v[:15]), np.nanmean(v[-15:])
            mid = (lo + hi) / 2
            above = (v > mid) if hi > lo else (v < mid)
            idx = np.where(above)[0]
            sw.append({"phase": phase, "motif": m,
                       "along_axis_switch_pct_DESCRIPTIVE": pct[idx[0]] if len(idx) else np.nan})
    onset = onset.merge(pd.DataFrame(sw), on=["phase", "motif"])
    onset.to_csv(os.path.join(C.TAB, "motif_onset.csv"), index=False)

    # circularity check: descriptive switch point vs real-time onset fraction
    circ = []
    for phase in C.PHASES:
        o = onset[(onset.phase == phase) & onset["fraction_of_72h_change_present_at_24h"].notna()]
        r = stats.spearmanr(o["along_axis_switch_pct_DESCRIPTIVE"],
                            o["fraction_of_72h_change_present_at_24h"],
                            nan_policy="omit")
        circ.append({"phase": phase, "n_motifs": len(o),
                     "spearman_alongaxis_switch_vs_realtime_onset": float(r.statistic),
                     "p": float(r.pvalue),
                     "note": "descriptive only; the axis is built from these motifs"})
    pd.DataFrame(circ).to_csv(os.path.join(C.TAB, "onset_circularity_check.csv"), index=False)

    # -------------------------------------------- refeeding return completeness ---
    ret = []
    for phase in C.PHASES:
        sub = df[df.phase == phase]
        fed = sub[sub.metabolic_state == "Fed"]
        fas = sub[sub.metabolic_state == "72hr fast"]
        for refst in ["72hr fast + 12hr refeed", "72hr fast + 1 week refeed"]:
            ref = sub[sub.metabolic_state == refst]
            for m in C.MOTIFS:
                f, a, r = (fed["clr_" + m].mean(), fas["clr_" + m].mean(),
                           ref["clr_" + m].mean())
                gap = f - a
                ret.append({
                    "phase": phase, "refeed_state": refst, "motif": m,
                    "mean_clr_fed": f, "mean_clr_72h": a, "mean_clr_refed": r,
                    "fed_minus_fasted_gap": gap, "gap_large_enough_abs_ge_0.3": abs(gap) >= 0.3,
                    "return_completeness": (r - a) / gap if abs(gap) >= 0.3 else np.nan,
                })
    pd.DataFrame(ret).to_csv(os.path.join(C.TAB, "refeeding_return.csv"), index=False)

    # ------------------------------------------------------ cross-phase agreement ---
    cp = []
    for a, b in C.PAIRS:
        n = contrast_name(a, b)
        e = con[(con.phase == "Exploration") & (con.contrast == n)].set_index("motif")
        f = con[(con.phase == "Foraging") & (con.contrast == n)].set_index("motif")
        e, f = e.loc[C.MOTIFS], f.loc[C.MOTIFS]
        r = stats.pearsonr(e["hedges_g"], f["hedges_g"])
        rs = stats.spearmanr(e["hedges_g"], f["hedges_g"])
        both = (e["significant_q05"] & f["significant_q05"]).sum()
        cp.append({
            "contrast": n,
            "pearson_r_hedges_g": float(r.statistic), "pearson_p": float(r.pvalue),
            "spearman_rho_hedges_g": float(rs.statistic),
            "n_sig_Exploration": int(e["significant_q05"].sum()),
            "n_sig_Foraging": int(f["significant_q05"].sum()),
            "n_sig_both": int(both),
            "n_same_direction": int((np.sign(e["diff_clr_A_minus_B"]) ==
                                     np.sign(f["diff_clr_A_minus_B"])).sum()),
            "n_sig_both_and_same_direction": int(((e["significant_q05"] & f["significant_q05"]) &
                                                  (np.sign(e["diff_clr_A_minus_B"]) ==
                                                   np.sign(f["diff_clr_A_minus_B"]))).sum()),
            "note": "same 94 animals in both phases: internal consistency, NOT replication",
        })
    pd.DataFrame(cp).to_csv(os.path.join(C.TAB, "cross_phase_agreement.csv"), index=False)

    oe = onset[onset.phase == "Exploration"].set_index("motif").loc[C.MOTIFS]
    of = onset[onset.phase == "Foraging"].set_index("motif").loc[C.MOTIFS]
    pd.DataFrame({
        "motif": C.MOTIFS,
        "onset_class_Exploration": oe["onset_class"].to_numpy(),
        "onset_class_Foraging": of["onset_class"].to_numpy(),
        "class_agrees": oe["onset_class"].to_numpy() == of["onset_class"].to_numpy(),
        "g_72h_Exploration": oe["g_72h_vs_Fed"].to_numpy(),
        "g_72h_Foraging": of["g_72h_vs_Fed"].to_numpy(),
    }).to_csv(os.path.join(C.TAB, "cross_phase_onset_agreement.csv"), index=False)

    # ------------------- is Fed intermediate between 72 h and +1 wk refeed? ------
    # Independent of the diffusion axis: project each animal onto the straight line
    # in 21-motif CLR space joining the 72 h-fast centroid (t = 0) to the +1 wk
    # refeed centroid (t = 1).  Fed is not used to define the line.
    proj, permotif = [], []
    for phase in C.PHASES:
        sub = df[df.phase == phase]
        X = sub[C.clr_cols()].to_numpy(float)
        c0 = X[(sub.metabolic_state == "72hr fast").to_numpy()].mean(0)
        c1 = X[(sub.metabolic_state == "72hr fast + 1 week refeed").to_numpy()].mean(0)
        d = c1 - c0
        t = (X - c0) @ d / (d @ d)
        p = sub[["animal_id", "metabolic_state"]].copy()
        p["phase"] = phase
        p["projection_72h_to_1wk"] = t
        proj.append(p)
        for j, mo in enumerate(C.MOTIFS):
            gap = c1[j] - c0[j]
            fed = sub.loc[sub.metabolic_state == "Fed", "clr_" + mo].mean()
            permotif.append({
                "phase": phase, "motif": mo,
                "mean_clr_72h": c0[j], "mean_clr_1wk": c1[j], "mean_clr_Fed": fed,
                "gap_1wk_minus_72h": gap,
                "gap_large_enough_abs_ge_0.3": abs(gap) >= 0.3,
                "fed_position_0_is_72h_1_is_1wk":
                    (fed - c0[j]) / gap if abs(gap) >= 0.3 else np.nan})
    proj = pd.concat(proj, ignore_index=True)
    proj.to_csv(os.path.join(C.TAB, "fed_intermediate_projection.csv"), index=False)
    permotif = pd.DataFrame(permotif)
    permotif["fed_strictly_between"] = permotif.fed_position_0_is_72h_1_is_1wk.between(
        0, 1, inclusive="neither")
    permotif.to_csv(os.path.join(C.TAB, "fed_intermediate_per_motif.csv"), index=False)
    for phase in C.PHASES:
        q = permotif[(permotif.phase == phase) & permotif["gap_large_enough_abs_ge_0.3"]]
        med = proj[(proj.phase == phase) &
                   (proj.metabolic_state == "Fed")].projection_72h_to_1wk.median()
        print(f"{phase}: Fed projection median {med:.3f} (0 = 72 h, 1 = +1 wk); "
              f"Fed strictly between in {int(q.fed_strictly_between.sum())} of "
              f"{len(q)} motifs with a usable gap")

    # --------------------------------------- how different the two phases are ---
    w = df.pivot_table(index="animal_id", columns="phase", values=C.clr_cols())
    pr = []
    for m in C.MOTIFS:
        e = w[("clr_" + m, "Exploration")].to_numpy()
        f = w[("clr_" + m, "Foraging")].to_numpy()
        ok = ~(np.isnan(e) | np.isnan(f))
        st = stats.wilcoxon(e[ok], f[ok])
        d = e[ok] - f[ok]
        pr.append({"motif": m, "n_animals": int(ok.sum()),
                   "mean_clr_Exploration": e[ok].mean(), "mean_clr_Foraging": f[ok].mean(),
                   "mean_paired_diff_E_minus_F": d.mean(),
                   "wilcoxon_W": float(st.statistic), "p": float(st.pvalue),
                   "spearman_within_animal": float(stats.spearmanr(e[ok], f[ok]).statistic)})
    pr = pd.DataFrame(pr)
    pr["q_bh"] = C.fdr_bh(pr["p"])
    pr["significant_q05"] = pr["q_bh"] < 0.05
    pr.to_csv(os.path.join(C.TAB, "phase_difference.csv"), index=False)

    # overall within-animal correlation of the whole CLR profile across phases
    E = w.xs("Exploration", level="phase", axis=1)[["clr_" + m for m in C.MOTIFS]]
    F = w.xs("Foraging", level="phase", axis=1)[["clr_" + m for m in C.MOTIFS]]
    per_animal = [stats.spearmanr(E.iloc[i], F.iloc[i]).statistic for i in range(len(E))]
    pd.DataFrame({"animal_id": E.index, "spearman_profile_E_vs_F": per_animal}).to_csv(
        os.path.join(C.TAB, "within_animal_phase_profile_correlation.csv"), index=False)

    print("motifs differing between phases (BH q<0.05): "
          f"{int(pr['significant_q05'].sum())} of 21")
    print(f"median within-animal profile Spearman: {np.median(per_animal):.3f}")
    print("gatekeepers total:", int(con["gatekeeper"].sum()))
    print("02_motifs done")


if __name__ == "__main__":
    main()
