"""01 - fasted-anchored diffusion pseudotime per phase, and every axis diagnostic.

Builds the manifold independently for Exploration and for Foraging (never pooled),
roots the diffusion pseudotime at the fasted extreme, percentile-rescales so that
0 = most fasted-like and 100 = most fed-like, and writes the axis tables.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache_ffr")
os.makedirs(os.environ["NUMBA_CACHE_DIR"], exist_ok=True)

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy import stats

import common as C

N_PERM = 10000
rng_global = np.random.default_rng(C.SEED)
sc.settings.verbosity = 0


# ----------------------------------------------------------------- manifold ---
def build_manifold(sub):
    """scale(max 10) -> 10 PCs -> 15-NN graph -> 10-component diffusion map."""
    X = sub[C.clr_cols()].to_numpy(float)
    a = ad.AnnData(X.copy(), obs=sub[["animal_id", "metabolic_state"]].reset_index(drop=True))
    sc.pp.scale(a, max_value=10)
    sc.tl.pca(a, n_comps=10, svd_solver="arpack", random_state=C.SEED)
    sc.pp.neighbors(a, n_neighbors=15, random_state=C.SEED)
    sc.tl.diffmap(a, n_comps=10, random_state=C.SEED)
    return a


def auc(x, y):
    """Probability a random x exceeds a random y (ties at 0.5)."""
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return u / (len(x) * len(y))


def choose_component(a, states):
    """Non-trivial diffusion component best separating Fed from 72 h fast.

    Returns (index, oriented sign, AUC table).  The sign orients the component so
    that Fed scores HIGH, i.e. high = fed-like, low = fasted-like.
    """
    D = a.obsm["X_diffmap"]
    fed = (states == "Fed").to_numpy()
    f72 = (states == "72hr fast").to_numpy()
    rows = []
    for k in range(1, D.shape[1]):              # column 0 is the trivial component
        A = auc(D[fed, k], D[f72, k])
        rows.append({"component": f"DC{k}", "k": k, "auc_fed_vs_72h": A,
                     "separation": abs(A - 0.5)})
    t = pd.DataFrame(rows).sort_values("separation", ascending=False)
    k = int(t.iloc[0]["k"])
    sign = 1.0 if t.iloc[0]["auc_fed_vs_72h"] > 0.5 else -1.0
    return k, sign, t


def dpt_from(a, iroot):
    a = a.copy()
    a.uns["iroot"] = int(iroot)
    sc.tl.dpt(a, n_dcs=10)
    return a.obs["dpt_pseudotime"].to_numpy(float)


def percentile(v):
    """Rank-rescale to 0..100; 0 = smallest pseudotime (the root end)."""
    r = stats.rankdata(v, method="average")
    return (r - 1) / (len(v) - 1) * 100.0


# --------------------------------------------------------- permutation tests ---
def perm_matrix(n, n_perm, rng):
    return rng.permuted(np.tile(np.arange(n), (n_perm, 1)), axis=1)


def _group_slices(labels, order):
    """Sort indices so each state is contiguous; return order index + slices."""
    idx = np.concatenate([np.where(labels == s)[0] for s in order])
    sizes = [int((labels == s).sum()) for s in order]
    sl, start = [], 0
    for s in sizes:
        sl.append(slice(start, start + s))
        start += s
    return idx, sl


def stat_kruskal(V, sl):
    """Kruskal-Wallis H on each row of V (values already grouped by the slices)."""
    N = V.shape[1]
    R = stats.rankdata(V, axis=1)
    tot = 0.0
    for s in sl:
        tot = tot + R[:, s].sum(axis=1) ** 2 / (s.stop - s.start)
    return 12.0 / (N * (N + 1)) * tot - 3 * (N + 1)


def stat_order_spearman(V, sl):
    """Spearman rho of value against ordinal state score (first slice scores highest)."""
    score = np.concatenate([np.full(s.stop - s.start, len(sl) - i)
                            for i, s in enumerate(sl)]).astype(float)
    R = stats.rankdata(V, axis=1)
    sc_r = stats.rankdata(score)
    a = R - R.mean(axis=1, keepdims=True)
    b = sc_r - sc_r.mean()
    return (a @ b) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum())


def stat_excursion(V, sl):
    """min(med Fed - med 72h, med refed - med 72h): requires BOTH arms of the V."""
    m_fed = np.median(V[:, sl[0]], axis=1)
    m_72 = np.median(V[:, sl[1]], axis=1)
    m_ref = np.median(V[:, sl[2]], axis=1)
    return np.minimum(m_fed - m_72, m_ref - m_72)


def stat_between(V, sl):
    """min(med Fed - med 24h, med 24h - med 72h): 24 h strictly between."""
    m_fed = np.median(V[:, sl[0]], axis=1)
    m_24 = np.median(V[:, sl[1]], axis=1)
    m_72 = np.median(V[:, sl[2]], axis=1)
    return np.minimum(m_fed - m_24, m_24 - m_72)


def run_perm(values, labels, order, statfun, n_perm, rng):
    """One-sided (greater) permutation test; shuffles state labels across animals."""
    idx, sl = _group_slices(labels, order)
    v = values[idx]
    obs = float(statfun(v[None, :], sl)[0])
    P = perm_matrix(len(v), n_perm, rng)
    null = statfun(v[P], sl)
    p = (1 + int((null >= obs - 1e-12).sum())) / (n_perm + 1)
    z = (obs - null.mean()) / null.std(ddof=1) if null.std(ddof=1) > 0 else np.nan
    return obs, p, float(z), null


def stat_meddiff(V, sl):
    """median(group 0) - median(group 1)."""
    return np.median(V[:, sl[0]], axis=1) - np.median(V[:, sl[1]], axis=1)


TESTS = {
    "five_states_differ": (C.STATES_TIME, stat_kruskal,
                           "Kruskal-Wallis H across all five states", "crosses batch"),
    "fasting_arm_ordered": (["Fed", "24hr fast", "72hr fast"], stat_order_spearman,
                            "Spearman rho, Fed > 24 h > 72 h along the fed-like axis",
                            "crosses batch (24 h is a separate batch)"),
    "out_and_back_excursion": (["Fed", "72hr fast", "REFED"], stat_excursion,
                               "min(median Fed - median 72 h, median refed - median 72 h)",
                               "crosses batch (refeeding is a separate batch with no Fed animals)"),
    "24h_strictly_between": (["Fed", "24hr fast", "72hr fast"], stat_between,
                             "min(median Fed - median 24 h, median 24 h - median 72 h)",
                             "crosses batch (24 h is a separate batch)"),
    # the single clean, within-batch comparison in the whole design
    "fed_vs_72h_within_batch": (["Fed", "72hr fast"], stat_meddiff,
                                "median Fed - median 72 h, batch 72hr_fast only",
                                "WITHIN BATCH - the only comparison free of batch confounding"),
    # does recovery overshoot the fed end?  tested, not assumed
    "refeed12h_above_Fed": (["72hr fast + 12hr refeed", "Fed"], stat_meddiff,
                            "median +12 h refeed - median Fed (one-sided, greater)",
                            "crosses batch (refeeding is a separate batch with no Fed animals)"),
    "refeed1wk_above_Fed": (["72hr fast + 1 week refeed", "Fed"], stat_meddiff,
                            "median +1 wk refeed - median Fed (one-sided, greater)",
                            "crosses batch (refeeding is a separate batch with no Fed animals)"),
    # is Fed intermediate between the two extremes of the axis?
    "Fed_strictly_between_72h_and_1wk": (["72hr fast + 1 week refeed", "Fed", "72hr fast"],
                                         stat_between,
                                         "min(median +1 wk refeed - median Fed, "
                                         "median Fed - median 72 h), positive only if "
                                         "Fed lies strictly between the two extremes",
                                         "crosses batch (refeeding is a separate batch "
                                         "with no Fed animals)"),
    "refeed1wk_above_refeed12h": (["72hr fast + 1 week refeed", "72hr fast + 12hr refeed"],
                                  stat_meddiff,
                                  "median +1 wk refeed - median +12 h refeed (one-sided, greater)",
                                  "same batch (both refeeding states are in batch refed)"),
}


def test_subset(sub, name):
    """Rows and label vector used by one test (REFED pools both refeeding states)."""
    order, fun, desc, batchnote = TESTS[name]
    lab = sub["metabolic_state"].copy()
    if "REFED" in order:
        lab = lab.replace({"72hr fast + 12hr refeed": "REFED",
                           "72hr fast + 1 week refeed": "REFED"})
    keep = lab.isin(order).to_numpy()
    if name == "fed_vs_72h_within_batch":          # restrict to the shared batch
        keep = keep & (sub["batch"] == "72hr_fast").to_numpy()
    return sub[keep], lab[keep].to_numpy(), order, fun, desc, batchnote


# ------------------------------------------------------------------- driver ---
def main():
    df = C.load()
    print(f"pseudocount = {df.attrs['pseudocount']:.4g}")
    sess_rows, diag_rows, perm_rows, val_rows, conf_rows, stab_rows, dc_rows = \
        [], [], [], [], [], [], []
    cmp_rows = []

    for phase in C.PHASES:
        sub = df[df.phase == phase].reset_index(drop=True)
        states = sub["metabolic_state"]
        a = build_manifold(sub)
        k, sign, auct = choose_component(a, states)
        auct.insert(0, "phase", phase)
        dc_rows.append(auct)
        dc = sign * a.obsm["X_diffmap"][:, k]          # high = fed-like

        # --- root at the fasted extreme: the 72 h session furthest toward fasted ---
        i72 = np.where((states == "72hr fast").to_numpy())[0]
        root_fasted = int(i72[np.argmin(dc[i72])])
        # --- comparison axis rooted at the fed extreme ---
        ifed = np.where((states == "Fed").to_numpy())[0]
        root_fed = int(ifed[np.argmax(dc[ifed])])

        dpt_fasted = dpt_from(a, root_fasted)
        dpt_fed = dpt_from(a, root_fed)
        pct_fasted = percentile(dpt_fasted)            # 0 = most fasted-like
        pct_fed = percentile(dpt_fed)                  # 0 = most fed-like
        rho_roots = stats.spearmanr(pct_fasted, pct_fed)

        s = sub[["animal_id", "mouse_id", "sex", "metabolic_state", "phase", "batch",
                 "trial", "arena", "latency_to_emerge", "unassigned_frac",
                 "labelled_frames"]].copy()
        s["dpt_fasted_root"] = dpt_fasted
        s["pseudotime_pct"] = pct_fasted
        s["dpt_fed_root"] = dpt_fed
        s["pct_fed_anchored"] = pct_fed
        s["is_root_fasted"] = np.arange(len(s)) == root_fasted
        s["is_root_fed"] = np.arange(len(s)) == root_fed
        s["diffusion_component"] = dc
        sess_rows.append(s)

        # does the fasted-rooted axis actually run toward Fed?
        med = s.groupby("metabolic_state")["pseudotime_pct"].median()
        diag_rows.append({
            "phase": phase, "n_sessions": len(s),
            "chosen_component": f"DC{k}",
            "auc_fed_vs_72h_oriented": float(auct.iloc[0]["auc_fed_vs_72h"]),
            "orientation_sign": sign,
            "root_fasted_animal": s.loc[root_fasted, "animal_id"],
            "root_fasted_state": s.loc[root_fasted, "metabolic_state"],
            "root_fed_animal": s.loc[root_fed, "animal_id"],
            "median_pct_Fed": float(med["Fed"]),
            "median_pct_72h": float(med["72hr fast"]),
            "fed_above_72h": bool(med["Fed"] > med["72hr fast"]),
            "spearman_fasted_vs_fed_anchored": float(rho_roots.statistic),
            "spearman_fasted_vs_fed_anchored_p": float(rho_roots.pvalue),
            "pseudocount": df.attrs["pseudocount"],
        })

        # ------------------------------------------------- permutation tests ---
        for name in TESTS:
            ss, lab, order, fun, desc, batchnote = test_subset(s, name)
            vals = ss["pseudotime_pct"].to_numpy()
            rng = np.random.default_rng(C.SEED)
            obs, p, z, null = run_perm(vals, lab, order, fun, N_PERM, rng)
            # leave-one-animal-out
            loo_p, loo_obs = [], []
            for d in range(len(ss)):
                m = np.ones(len(ss), bool); m[d] = False
                o2, p2, _, _ = run_perm(vals[m], lab[m], order, fun, N_PERM,
                                        np.random.default_rng(C.SEED))
                loo_p.append(p2); loo_obs.append(o2)
            loo_p = np.array(loo_p)
            perm_rows.append({
                "phase": phase, "test": name, "statistic_description": desc,
                "batch_status": batchnote,
                "n_animals": len(ss), "observed": obs, "p_perm": p,
                "p_reported": C.pfloor(p, N_PERM), "z_vs_null": z,
                "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
                "n_perm": N_PERM,
                "loo_p_max": float(loo_p.max()), "loo_p_median": float(np.median(loo_p)),
                "loo_obs_min": float(np.min(loo_obs)), "loo_obs_max": float(np.max(loo_obs)),
                "loo_n_fail_0.05": int((loo_p > 0.05).sum()),
                "survives_loo": bool((loo_p <= 0.05).all()),
                "worst_loo_animal": ss["animal_id"].to_numpy()[int(np.argmax(loo_p))],
            })

        # ---- same tests on the FED-anchored axis, to see what the root changes ---
        s_cmp = s.copy()
        # 100 - fed-anchored percentile puts both axes on a common "fed-like" scale
        s_cmp["pseudotime_pct"] = 100 - s_cmp["pct_fed_anchored"]
        for name in TESTS:
            ss, lab, order, fun, desc, _ = test_subset(s_cmp, name)
            o2, p2, z2, _ = run_perm(ss["pseudotime_pct"].to_numpy(), lab, order, fun,
                                     N_PERM, np.random.default_rng(C.SEED))
            ssf, labf, *_ = test_subset(s, name)
            o1, p1, z1, _ = run_perm(ssf["pseudotime_pct"].to_numpy(), labf, order, fun,
                                     N_PERM, np.random.default_rng(C.SEED))
            cmp_rows.append({
                "phase": phase, "test": name,
                "fasted_anchored_observed": o1, "fasted_anchored_p": p1,
                "fed_anchored_observed": o2, "fed_anchored_p": p2,
                "same_conclusion_at_0.05": bool((p1 < .05) == (p2 < .05)),
            })

        # ---------------------------------------------------- root stability ---
        rhos = []
        for alt in i72:
            if alt == root_fasted:
                continue
            p_alt = percentile(dpt_from(a, int(alt)))
            rhos.append(stats.spearmanr(pct_fasted, p_alt).statistic)
        rhos = np.array(rhos)
        stab_rows.append({
            "phase": phase, "n_alternative_roots": len(rhos),
            "spearman_median": float(np.median(rhos)),
            "spearman_q1": float(np.percentile(rhos, 25)),
            "spearman_q3": float(np.percentile(rhos, 75)),
            "spearman_min": float(rhos.min()), "spearman_max": float(rhos.max()),
            "n_below_0.9": int((rhos < 0.9).sum()),
        })

        # ------------------------------------------- independent validation ---
        lat = s.dropna(subset=["latency_to_emerge"])
        r = stats.spearmanr(lat["pseudotime_pct"], lat["latency_to_emerge"])
        # partial Spearman controlling the unassigned-frame fraction
        def resid(x, z):
            x, z = stats.rankdata(x), stats.rankdata(z)
            b = np.polyfit(z, x, 1)
            return x - np.polyval(b, z)
        rp = stats.pearsonr(resid(lat["pseudotime_pct"], lat["unassigned_frac"]),
                            resid(lat["latency_to_emerge"], lat["unassigned_frac"]))
        val_rows.append({
            "phase": phase, "n_sessions_with_latency": len(lat),
            "states_with_latency": "Fed, 24hr fast, 72hr fast",
            "spearman_pseudotime_vs_latency": float(r.statistic),
            "p": float(r.pvalue),
            "partial_spearman_controlling_unassigned": float(rp.statistic),
            "partial_p": float(rp.pvalue),
        })

        # ----------------------------------------------- technical covariates ---
        for cov in ["unassigned_frac", "trial"]:
            rr = stats.spearmanr(s["pseudotime_pct"], s[cov])
            conf_rows.append({"phase": phase, "covariate": cov, "test": "Spearman",
                              "statistic": float(rr.statistic), "p": float(rr.pvalue),
                              "n": len(s)})
        gs = [g["pseudotime_pct"].to_numpy() for _, g in s.groupby("arena")]
        kw = stats.kruskal(*gs) if len(gs) > 1 else None
        conf_rows.append({"phase": phase, "covariate": "arena",
                          "test": f"Kruskal-Wallis ({len(gs)} arenas)",
                          "statistic": float(kw.statistic) if kw else np.nan,
                          "p": float(kw.pvalue) if kw else np.nan, "n": len(s)})
        mw = stats.mannwhitneyu(s.loc[s.sex == "Male", "pseudotime_pct"],
                                s.loc[s.sex == "Female", "pseudotime_pct"])
        conf_rows.append({"phase": phase, "covariate": "sex",
                          "test": "Mann-Whitney (Male vs Female)",
                          "statistic": float(mw.statistic), "p": float(mw.pvalue),
                          "n": len(s)})

        # rebuild on well-tracked sessions only (<=25% unassigned)
        keep = (sub["unassigned_frac"] <= 0.25).to_numpy()
        sub_w = sub[keep].reset_index(drop=True)
        aw = build_manifold(sub_w)
        kw2, sw, _ = choose_component(aw, sub_w["metabolic_state"])
        dcw = sw * aw.obsm["X_diffmap"][:, kw2]
        i72w = np.where((sub_w["metabolic_state"] == "72hr fast").to_numpy())[0]
        pw = percentile(dpt_from(aw, int(i72w[np.argmin(dcw[i72w])])))
        rr = stats.spearmanr(pct_fasted[keep], pw)
        conf_rows.append({
            "phase": phase, "covariate": "axis rebuilt on <=25% unassigned",
            "test": f"Spearman vs full axis on the {int(keep.sum())} retained sessions",
            "statistic": float(rr.statistic), "p": float(rr.pvalue),
            "n": int(keep.sum())})
        sw2 = sub_w[["animal_id", "metabolic_state"]].copy()
        sw2["phase"] = phase; sw2["pct_welltracked"] = pw
        sw2["pct_full_axis"] = pct_fasted[keep]
        sw2.to_csv(os.path.join(C.TAB, f"welltracked_axis_{phase}.csv"), index=False)

        print(f"{phase}: DC{k} sign {sign:+.0f}  root {s.loc[root_fasted,'animal_id']}  "
              f"med Fed {med['Fed']:.1f} / 72h {med['72hr fast']:.1f}  "
              f"rho(fasted,fed-anchored) {rho_roots.statistic:+.4f}")

    sess = pd.concat(sess_rows, ignore_index=True)
    sess.to_csv(os.path.join(C.TAB, "session_pseudotime.csv"), index=False)
    pd.concat(dc_rows, ignore_index=True).to_csv(
        os.path.join(C.TAB, "diffusion_component_selection.csv"), index=False)
    pd.DataFrame(diag_rows).to_csv(os.path.join(C.TAB, "axis_diagnostics.csv"), index=False)
    pd.DataFrame(perm_rows).to_csv(os.path.join(C.TAB, "permutation_tests.csv"), index=False)
    pd.DataFrame(val_rows).to_csv(os.path.join(C.TAB, "axis_validation.csv"), index=False)
    pd.DataFrame(conf_rows).to_csv(os.path.join(C.TAB, "confound_controls.csv"), index=False)
    pd.DataFrame(stab_rows).to_csv(os.path.join(C.TAB, "root_stability.csv"), index=False)
    pd.DataFrame(cmp_rows).to_csv(os.path.join(C.TAB, "axis_root_comparison.csv"), index=False)

    # state summary: medians and IQRs per state per phase
    rows = []
    for (phase, st), g in sess.groupby(["phase", "metabolic_state"]):
        v = g["pseudotime_pct"]
        rows.append({"phase": phase, "metabolic_state": st, "n_animals": len(g),
                     "median_pct": v.median(), "q1_pct": v.quantile(.25),
                     "q3_pct": v.quantile(.75), "iqr_pct": v.quantile(.75) - v.quantile(.25),
                     "min_pct": v.min(), "max_pct": v.max(),
                     "mean_pct": v.mean(),
                     "median_pct_fed_anchored": g["pct_fed_anchored"].median()})
    pd.DataFrame(rows).to_csv(os.path.join(C.TAB, "state_summary.csv"), index=False)
    print("01_axis done")


if __name__ == "__main__":
    main()
