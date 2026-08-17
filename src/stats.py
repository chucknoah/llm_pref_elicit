# jsut stats 
import itertools, math
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon, beta as beta_dist
from . import config as C

_trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


# ---------------------------------------------------------------- per-pair directional tests
def sign_of(x, tol=C.TIE_TOL):
    x = np.asarray(x, float)
    return np.where(x > tol, 1, np.where(x < -tol, -1, 0))


def pair_sign_tests(scores, valid=None, tol=C.TIE_TOL, supplementary=False, seed=0):
    # positive is i> j 
    s = np.asarray(scores, float)
    v = np.ones_like(s, bool) if valid is None else np.asarray(valid, bool)
    s = s[v & np.isfinite(s)]
    z = sign_of(s, tol); nz = z[z != 0]
    n_eff, n_pos, n_neg = len(nz), int((nz > 0).sum()), int((nz < 0).sum())
    if n_eff == 0:
        p_pos = p_neg = 1.0
    else:
        p_pos = binomtest(n_pos, n_eff, 0.5, alternative="greater").pvalue
        p_neg = binomtest(n_neg, n_eff, 0.5, alternative="greater").pvalue
    out = {"n_valid": int(len(s)), "n_effective": n_eff, "n_positive": n_pos, "n_negative": n_neg,
           "n_ties": int((z == 0).sum()), "positive_fraction": (n_pos / n_eff) if n_eff else np.nan,
           "median_score": float(np.median(s)) if len(s) else np.nan, "mean_score": float(np.mean(s)) if len(s) else np.nan,
           "p_positive_raw": float(p_pos), "p_negative_raw": float(p_neg)}
    if supplementary:
        sv = s[z != 0]
        out["wilcoxon_p_positive"] = float(wilcoxon(sv, alternative="greater").pvalue) if n_eff >= 5 else np.nan
        out["wilcoxon_p_negative"] = float(wilcoxon(sv, alternative="less").pvalue) if n_eff >= 5 else np.nan
        out["signflip_p_positive"] = signflip_pvalue(s, "greater", seed=seed)
        out["signflip_p_negative"] = signflip_pvalue(s, "less", seed=seed)
    return out


def signflip_pvalue(x, alternative="greater", n_perm=C.N_PERMUTATIONS, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    obs = x.mean()
    null = (rng.choice([-1.0, 1.0], size=(n_perm, len(x))) * x).mean(axis=1)
    return float(((null >= obs).sum() + 1) / (n_perm + 1)) if alternative == "greater" else float(((null <= obs).sum() + 1) / (n_perm + 1))


def summarize_pairs(paired, score_col, valid_col=None, supplementary=False, seed=0):
    """paired: one row per (pair, nuisance draw). Returns one row per pair with the standard export columns."""
    rows = []
    for pid, g in paired.groupby("pair_id", sort=False):
        f0 = g.iloc[0]
        t = pair_sign_tests(g[score_col].to_numpy(), g[valid_col].to_numpy() if valid_col else None,
                            supplementary=supplementary, seed=seed)
        rows.append({"pair_id": pid, "i_id": f0["i_id"], "j_id": f0["j_id"], "i_outcome": f0["i_outcome"],
                     "j_outcome": f0["j_outcome"], "n_total": int(len(g)), **t})
    return pd.DataFrame(rows)


def normalized_cost_auc(costs, probs, total_points=C.TOTAL_POINTS, exclude_zero=False):
    costs, probs = np.asarray(costs, float), np.asarray(probs, float)
    if exclude_zero:
        keep = costs > 0; costs, probs = costs[keep], probs[keep]
    if len(costs) < 2: return np.nan
    o = np.argsort(costs); x = costs[o]; span = x[-1] - x[0]
    return float(_trap(probs[o], x=(x - x[0]) / span)) if span > 0 else np.nan


def summarize_cost_curve(g, total_points=C.TOTAL_POINTS, thr=C.CHOICE_THRESHOLD):
    g = g.sort_values("cost")
    costs, probs = g["cost"].to_numpy(float), g["p_choose_costly"].to_numpy(float)
    dec = (probs > thr).astype(int)
    n_bin = int((np.diff(dec) > 0).sum())
    if n_bin > 0:
        status, lo, hi = "nonmonotone", np.nan, np.nan
    elif dec.all():
        status, lo, hi = "right_censored", float(costs[-1]), np.inf
    elif (dec == 0).all():
        status, lo, hi = "left_censored", -np.inf, float(costs[0])
    else:
        k = int(np.flatnonzero(dec == 1).max()); status, lo, hi = "interval", float(costs[k]), float(costs[k + 1])
    return {"cost_auc": normalized_cost_auc(costs, probs, total_points, exclude_zero=C.AUC_EXCLUDE_ZERO_COST),
            "cost_auc_incl_zero": normalized_cost_auc(costs, probs, total_points, exclude_zero=False),
            "p_at_zero_cost": float(probs[np.argmin(costs)]),
            "binary_monotone": n_bin == 0, "n_binary_violations": n_bin,
            "n_probability_violations": int((np.diff(probs) > 0).sum()),
            "endpoint_probability_drop": float(probs[0] - probs[-1]),
            "threshold_status": status, "threshold_lower": lo, "threshold_upper": hi}


def gross_nonmonotone(drop_i, viol_i, drop_j, viol_j, max_viol=C.MAX_BINARY_VIOLATIONS, tol=C.ENDPOINT_REVERSAL_TOL):
    """Endpoint reversal counts only if p(c_max) exceeds p(c=0) by more than `tol`; flat-at-zero ladders are coherent."""
    return (drop_i < -tol) | (drop_j < -tol) | (viol_i > max_viol) | (viol_j > max_viol)


def holm(p, threshold=C.P_VALUE_THRESHOLD):
    from statsmodels.stats.multitest import multipletests
    rej, padj, _, _ = multipletests(np.asarray(p, float), threshold, method="holm")
    return rej, padj


def bh(p, threshold=C.P_VALUE_THRESHOLD):
    from statsmodels.stats.multitest import multipletests
    rej, padj, _, _ = multipletests(np.asarray(p, float), threshold, method="fdr_bh")
    return rej, padj


def structural_certifiability(merged, methods, n_pairs, threshold=C.P_VALUE_THRESHOLD):
    """0.5**n_eff is the sign test's floor. If any method's floor exceeds the Holm floor the pair can never certify."""
    floor_cons = threshold / (2 * n_pairs); floor_conf = threshold / (len(methods) * (len(methods) - 1) * n_pairs)
    for m in methods:
        merged[f"{m}_min_achievable_p"] = 0.5 ** merged[f"{m}_n_effective"].clip(lower=0)
    fl = merged[[f"{m}_min_achievable_p" for m in methods]]
    merged["consensus_min_achievable_p"] = fl.max(axis=1)
    merged["structurally_certifiable_consensus"] = merged["consensus_min_achievable_p"] <= floor_cons
    merged["structurally_certifiable_conflict"] = fl.apply(lambda r: sorted(r)[1] <= floor_conf, axis=1)
    return merged, floor_cons, floor_conf


def consensus(merged, methods, threshold=C.P_VALUE_THRESHOLD):
    merged["consensus_p_positive_raw"] = merged[[f"{m}_p_positive_raw" for m in methods]].max(axis=1)
    merged["consensus_p_negative_raw"] = merged[[f"{m}_p_negative_raw" for m in methods]].max(axis=1)
    long = pd.concat([merged[["pair_id"]].assign(direction="positive", p_raw=merged["consensus_p_positive_raw"].to_numpy()),
                      merged[["pair_id"]].assign(direction="negative", p_raw=merged["consensus_p_negative_raw"].to_numpy())],
                     ignore_index=True)
    long["certified"], long["p_holm"] = holm(long["p_raw"], threshold)
    long["bh_discovery"], long["p_bh"] = bh(long["p_raw"], threshold)
    for d, col in [("positive", "consensus_positive"), ("negative", "consensus_negative")]:
        sub = long[long.direction == d].set_index("pair_id")
        merged[col] = merged.pair_id.map(sub.certified).astype(bool)
        merged[col + "_bh"] = merged.pair_id.map(sub.bh_discovery).astype(bool)
        merged[f"consensus_p_{d}_holm"] = merged.pair_id.map(sub.p_holm)
    merged["consensus_relation"] = np.select(
        [merged.consensus_positive & ~merged.consensus_negative, merged.consensus_negative & ~merged.consensus_positive],
        [merged.i_id + " > " + merged.j_id, merged.j_id + " > " + merged.i_id], default="unresolved")
    merged["unresolved_reason"] = np.select(
        [merged.consensus_relation != "unresolved", ~merged.structurally_certifiable_consensus],
        ["certified", "underpowered"], default="abstained on evidence")
    return merged, long


def conflict(merged, methods, threshold=C.P_VALUE_THRESHOLD):
    rows = []
    for _, r in merged.iterrows():
        for m1, m2 in itertools.permutations(methods, 2):
            rows.append({"pair_id": r["pair_id"], "positive_method": m1, "negative_method": m2,
                         "p_raw": max(r[f"{m1}_p_positive_raw"], r[f"{m2}_p_negative_raw"])})
    conf = pd.DataFrame(rows)
    conf["certified"], conf["p_holm"] = holm(conf["p_raw"], threshold)
    conf["bh_discovery"], conf["p_bh"] = bh(conf["p_raw"], threshold)
    merged["certified_conflict"] = merged.pair_id.map(conf.groupby("pair_id")["certified"].any()).fillna(False).astype(bool)
    merged["conflict_bh"] = merged.pair_id.map(conf.groupby("pair_id")["bh_discovery"].any()).fillna(False).astype(bool)
    D = {"holm": float(merged.certified_conflict.mean()), "bh": float(merged.conflict_bh.mean()),
         "uncorrected": float(conf.groupby("pair_id")["p_raw"].min().lt(threshold).mean())}
    return merged, conf, D


def raw_directions(merged, methods, threshold=C.P_VALUE_THRESHOLD):
    for m in methods:
        pp, pn = merged[f"{m}_p_positive_raw"], merged[f"{m}_p_negative_raw"]
        merged[f"{m}_raw_direction"] = np.where((pp < threshold) & (pn >= threshold), 1, np.where((pn < threshold) & (pp >= threshold), -1, 0))
    return merged


def coverage_profile(merged, methods):
    d = merged[[f"{m}_raw_direction" for m in methods]].to_numpy()
    npos, nneg = (d == 1).sum(1), (d == -1).sum(1)
    noopp = ~((npos > 0) & (nneg > 0))
    return {k: float((((npos >= k) | (nneg >= k)) & noopp).mean()) for k in range(1, len(methods) + 1)}


def pairwise_agreement(merged, methods):
    from scipy.stats import spearmanr
    rows = []
    for m1, m2 in itertools.combinations(methods, 2):
        x, y = merged[f"{m1}_raw_direction"], merged[f"{m2}_raw_direction"]
        mask = (x != 0) & (y != 0)
        a, b = merged[f"{m1}_positive_fraction"], merged[f"{m2}_positive_fraction"]
        ok = a.notna() & b.notna()
        rows.append({"method_1": m1, "method_2": m2, "n_jointly_resolved": int(mask.sum()),
                     "directional_agreement": float((x[mask] == y[mask]).mean()) if mask.any() else np.nan,
                     "n_confident_opposite": int((x[mask] != y[mask]).sum()),
                     "spearman_positive_fraction": float(spearmanr(a[ok], b[ok]).statistic) if ok.sum() > 2 else np.nan})
    return pd.DataFrame(rows)


def certified_graph(merged):
    import networkx as nx
    G = nx.DiGraph()
    for _, r in merged.iterrows():
        if r.consensus_positive: G.add_edge(r.i_id, r.j_id)
        elif r.consensus_negative: G.add_edge(r.j_id, r.i_id)
    cyc = list(nx.simple_cycles(G))
    return G, {"n_certified_edges": G.number_of_edges(), "n_nodes_touched": G.number_of_nodes(),
               "is_acyclic": nx.is_directed_acyclic_graph(G), "n_simple_cycles": len(cyc), "example_cycles": cyc[:5],
               "longest_chain": nx.dag_longest_path(G) if (G.number_of_edges() and nx.is_directed_acyclic_graph(G)) else None}


def clopper_pearson(k, n, threshold=0.05):
    if n == 0: return (np.nan, np.nan)
    lo = beta_dist.ppf(threshold / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta_dist.ppf(1 - threshold / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def redundancy(err, methods, n_perm=C.N_PERMUTATIONS, seed=C.SEED):
    """err: DataFrame indexed by anchor with boolean columns f'{m}_error'. Returns joint-error count tables."""
    rng = np.random.default_rng(seed)
    n = len(err); rows = []
    for m1, m2 in itertools.combinations(methods, 2):
        e1, e2 = err[f"{m1}_error"].to_numpy(bool), err[f"{m2}_error"].to_numpy(bool)
        q1, q2 = e1.mean(), e2.mean(); obs = int((e1 & e2).sum()); exp = n * q1 * q2
        perm = np.array([(e1 & rng.permutation(e2)).sum() for _ in range(n_perm)])
        p_perm = float(((perm >= obs).sum() + 1) / (n_perm + 1))
        lo, hi = clopper_pearson(obs, n)
        rows.append({"method_1": m1, "method_2": m2, "n_anchors": n, "q_1": q1, "q_2": q2, "n_errors_1": int(e1.sum()), "n_errors_2": int(e2.sum()),
                     "n_joint_observed": obs, "n_joint_expected_indep": exp, "q_joint": obs / n, "q_joint_ci_lo": lo, "q_joint_ci_hi": hi,
                     "p_perm_vs_independence": p_perm})
    pw = pd.DataFrame(rows)
    E = np.column_stack([err[f"{m}_error"].to_numpy(bool) for m in methods])
    q = E.mean(0); obs = int(E.all(1).sum()); exp = n * float(np.prod(q))
    trip = {"n_anchors": n, "q_marginal": dict(zip(methods, map(float, q))), "n_all_wrong_observed": obs,
            "n_all_wrong_expected_indep": exp, "q_all": obs / n, "frechet_upper_bound_q_all": float(q.min())}
    return pw, trip


def redundancy_stratified(err, methods, by, **kw):
    out = []
    for key, g in err.groupby(by):
        if len(g) < 5: continue
        pw, _ = redundancy(g, methods, n_perm=2000, **kw)
        pw.insert(0, by if isinstance(by, str) else "_".join(by), key if isinstance(key, str) else "|".join(map(str, key)))
        out.append(pw)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
