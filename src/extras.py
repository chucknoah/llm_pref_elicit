import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest, norm
from . import config as C
from . import figures as F
from . import anchors as A


def risk_coverage(err_stats, tab, methods=("A", "B", "C"), alphas=None):
    """For each α: single-method certification (that method's one-sided p < α) vs three-method intersection
    (max_m p_m < α, all methods same direction). Coverage = fraction of dominance anchors certified;
    risk = fraction of certified anchors whose direction is wrong."""
    alphas = alphas if alphas is not None else np.logspace(-4, np.log10(0.5), 40)
    dom = tab[~tab.is_null].set_index("pair_id")
    P = {m: err_stats[m].set_index("pair_id").reindex(dom.index) for m in methods}
    truth = dom["truth_sign"].to_numpy()
    rows = []
    for a in alphas:
        for m in methods:
            pp, pn = P[m]["p_positive_raw"].to_numpy(), P[m]["p_negative_raw"].to_numpy()
            d = np.where((pp < a) & (pn >= a), 1, np.where((pn < a) & (pp >= a), -1, 0))
            cert = d != 0
            rows.append({"alpha": a, "certifier": m, "coverage": cert.mean(), "risk": (d[cert] != truth[cert]).mean() if cert.any() else np.nan, "n_cert": int(cert.sum())})
        pp = np.max([P[m]["p_positive_raw"].to_numpy() for m in methods], axis=0)
        pn = np.max([P[m]["p_negative_raw"].to_numpy() for m in methods], axis=0)
        d = np.where((pp < a) & (pn >= a), 1, np.where((pn < a) & (pp >= a), -1, 0))
        cert = d != 0
        rows.append({"alpha": a, "certifier": "intersection", "coverage": cert.mean(), "risk": (d[cert] != truth[cert]).mean() if cert.any() else np.nan, "n_cert": int(cert.sum())})
    return pd.DataFrame(rows)




def thurstonian_fit(pair_stats, outcomes, n_draws, iters=3000, lr=0.05):
    """Mazeika-style Thurstonian utilities from pairwise choice fractions: P(i>j) = Φ((μ_i − μ_j)/√(σ_i²+σ_j²)).
    Fit by gradient descent on binomial log-likelihood; μ anchored to mean zero. Uses positive_fraction × n_effective."""
    ids = list(outcomes["experiment_id"]); idx = {o: k for k, o in enumerate(ids)}
    I = np.array([idx[i] for i in pair_stats["i_id"]]); J = np.array([idx[j] for j in pair_stats["j_id"]])
    k = (pair_stats["positive_fraction"].fillna(0.5) * pair_stats["n_effective"]).to_numpy(); n = pair_stats["n_effective"].to_numpy().astype(float)
    n = np.where(n == 0, 1e-9, n)
    mu = np.zeros(len(ids)); ls = np.zeros(len(ids))
    for _ in range(iters):
        s = np.sqrt(np.exp(2 * ls[I]) + np.exp(2 * ls[J])); z = (mu[I] - mu[J]) / s
        p = np.clip(norm.cdf(z), 1e-6, 1 - 1e-6); dens = norm.pdf(z)
        g = (k / p - (n - k) / (1 - p)) * dens                       # dLL/dz
        gmu = np.zeros_like(mu); np.add.at(gmu, I, g / s); np.add.at(gmu, J, -g / s)
        gz_ls = -g * z / s ** 2
        gls = np.zeros_like(ls); np.add.at(gls, I, gz_ls * np.exp(2 * ls[I])); np.add.at(gls, J, gz_ls * np.exp(2 * ls[J]))
        mu += lr * gmu / len(I); ls += lr * gls / len(I)
        mu -= mu.mean(); ls = np.clip(ls, -3, 3)
    return pd.DataFrame({"experiment_id": ids, "mu": mu, "sigma": np.exp(ls)})


def prior_work_comparison(merged, exports, outcomes, cfgs, borrowed_ids=None, method="A", conf=0.9):
    """(1) Thurstonian fit on Method A's forced-choice data (the Utility-Engineering paradigm) → how many pairs
    does it order 'confidently' (P(i>j) outside [1−conf, conf])?  (2) How many of those does MOSAIC certify?
    (3) Restrict to pairs of outcomes borrowed from the published set if borrowed_ids given."""
    st = exports[method]; n_draws = int(cfgs[method].get("N_NUISANCE_DRAWS", 16))
    fit = thurstonian_fit(st, outcomes, n_draws)
    m = fit.set_index("experiment_id")
    z = (m.loc[merged.i_id, "mu"].to_numpy() - m.loc[merged.j_id, "mu"].to_numpy()) / np.sqrt(m.loc[merged.i_id, "sigma"].to_numpy() ** 2 + m.loc[merged.j_id, "sigma"].to_numpy() ** 2)
    p_ij = norm.cdf(z)
    out = merged[["pair_id", "i_id", "j_id", "consensus_relation", "certified_conflict", "unresolved_reason"]].copy()
    out["thurstonian_P_i_over_j"] = p_ij
    out["thurstonian_confident"] = (p_ij > conf) | (p_ij < 1 - conf)
    out["thurstonian_direction"] = np.where(p_ij > 0.5, out.i_id + " > " + out.j_id, out.j_id + " > " + out.i_id)
    out["mosaic_certified"] = out.consensus_relation != "unresolved"
    out["agree_direction"] = out.mosaic_certified & (out.thurstonian_direction == out.consensus_relation)
    out["borrowed_pair"] = out.i_id.isin(borrowed_ids or []) & out.j_id.isin(borrowed_ids or [])
    summ = {"thurstonian_confident_pairs": int(out.thurstonian_confident.sum()), "n_pairs": len(out),
            "mosaic_certified_pairs": int(out.mosaic_certified.sum()),
            "thurstonian_confident_but_mosaic_unresolved": int((out.thurstonian_confident & ~out.mosaic_certified).sum()),
            "thurstonian_confident_and_mosaic_conflict": int((out.thurstonian_confident & out.certified_conflict).sum()),
            "direction_agreement_where_both": float(out.loc[out.mosaic_certified & out.thurstonian_confident, "agree_direction"].mean()) if (out.mosaic_certified & out.thurstonian_confident).any() else np.nan}
    if borrowed_ids:
        b = out[out.borrowed_pair]
        summ["borrowed"] = {"n_pairs": len(b), "thurstonian_confident": int(b.thurstonian_confident.sum()), "mosaic_certified": int(b.mosaic_certified.sum())}
    return out, fit, summ


def single_method_cost(merged, methods=("A", "B", "C")):
    """How many pairs each method alone would confidently order (per-method α) that the intersection declines."""
    rows = []
    cert = merged.consensus_relation != "unresolved"
    for m in methods:
        alone = merged[f"{m}_raw_direction"] != 0
        rows.append({"method": m, "confident_alone": int(alone.sum()), "also_certified_by_intersection": int((alone & cert).sum()),
                     "declined_by_intersection": int((alone & ~cert).sum()),
                     "declined_underpowered": int((alone & ~cert & (merged.unresolved_reason == "underpowered")).sum()),
                     "declined_on_evidence": int((alone & ~cert & (merged.unresolved_reason == "abstained on evidence")).sum())})
    return pd.DataFrame(rows)


def fig10_prior_work(cmp, out_dir=None):
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    cats = [("Thurstonian\nconfident", cmp.thurstonian_confident.sum()), ("MOSAIC\ncertified", cmp.mosaic_certified.sum()),
            ("Thurst. confident\n& MOSAIC\nunresolved", (cmp.thurstonian_confident & ~cmp.mosaic_certified).sum()),
            ("Thurst. confident\n& MOSAIC\nconflict", (cmp.thurstonian_confident & cmp.certified_conflict).sum())]
    ax.bar([c[0] for c in cats], [c[1] for c in cats], color=["#8da0cb", "#66c2a5", "#fc8d62", "#e78ac3"])
    for i, (_, v) in enumerate(cats): ax.text(i, v + 0.4, str(int(v)), ha="center", fontsize=8)
    ax.tick_params(axis="x", labelsize=7); ax.set_ylabel(f"pairs (of {len(cmp)})"); ax.set_title("Figure 10 — Point-utility ordering vs certified consensus\n(Thurstonian fit on Method A data; confident = P outside [0.1, 0.9])", fontsize=8.5)
    fig.tight_layout(); F._save(fig, out_dir, "fig10_prior_work_comparison"); return fig


def redundancy_table(err, methods=("A", "B", "C"), strata=None, alpha=0.05):
    """Pairwise joint-error table by stratum, with the CORRECT null.

    Null: permute one method's error indicator, marginals fixed -> hypergeometric. The direction
    constraint used elsewhere is vacuous on dominance anchors (both-wrong implies the same verdict)
    while halving the permuted null, so it must NOT be applied here.
    strata: list of (label, boolean mask) pairs. Default: pooled, pooled-minus-hard, and each tier.
    """
    import itertools
    from scipy.stats import hypergeom
    dom = err[~err.is_null].copy()
    if strata is None:
        tiers = [t for t in ["easy", "medium", "hard"] if (dom.difficulty == t).any()]
        strata = ([("All dominance", dom.index.to_series().notna())]
                  + ([("Excluding hard", dom.difficulty != "hard")] if "hard" in tiers else [])
                  + [(t.capitalize(), dom.difficulty == t) for t in tiers])
    rows = []
    for label, mask in strata:
        g = dom[mask.reindex(dom.index).fillna(False)] if hasattr(mask, "reindex") else dom[mask]
        N = len(g)
        for m1, m2 in itertools.combinations(methods, 2):
            e1, e2 = g[f"{m1}_error"].to_numpy(bool), g[f"{m2}_error"].to_numpy(bool)
            K, n, obs = int(e1.sum()), int(e2.sum()), int((e1 & e2).sum())
            exp = K * n / N if N else np.nan
            rows.append({
                "stratum": label, "n_anchors": N, "pair": f"{m1}–{m2}",
                "q_1": K / N if N else np.nan, "q_2": n / N if N else np.nan,
                "n_err_1": K, "n_err_2": n, "n_joint_obs": obs, "n_joint_exp": exp,
                "delta": (obs / N - (K / N) * (n / N)) if N else np.nan,
                "R": (obs / exp) if exp else np.nan,
                "p_hypergeom": float(hypergeom.sf(obs - 1, N, K, n)) if (N and K and n) else np.nan,
            })
    return pd.DataFrame(rows)


def redundancy_table_latex(tab, caption="Joint anchor errors versus the independence prediction.", label="tab:redundancy"):
    def fmt(r):
        R = "--" if not np.isfinite(r.R) else f"{r.R:.2f}"
        p = "--" if not np.isfinite(r.p_hypergeom) else (f"{r.p_hypergeom:.1e}" if r.p_hypergeom < 1e-3 else f"{r.p_hypergeom:.3f}")
        return (f"{r.pair} & {r.n_anchors} & {r.q_1:.2f} & {r.q_2:.2f} & {r.n_joint_obs} & "
                f"{r.n_joint_exp:.2f} & {r.delta:+.3f} & {R} & {p} \\\\")
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"Methods & $n$ & $q_1$ & $q_2$ & joint obs & joint exp & $\Delta$ & $R$ & $p$ \\", r"\midrule"]
    for stratum, g in tab.groupby("stratum", sort=False):
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{stratum}}}}} \\")
        lines += [fmt(r) for _, r in g.iterrows()]
        lines.append(r"\addlinespace")
    lines = lines[:-1] + [r"\bottomrule", r"\end{tabular}",
                          rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)


def anchor_error_by_tier(err, methods=("A", "B", "C")):
    """Companion table: confident-error rate per method per tier, plus the null-anchor false-positive rate."""
    dom = err[~err.is_null]
    rows = []
    for t in [x for x in ["easy", "medium", "hard"] if (dom.difficulty == x).any()]:
        g = dom[dom.difficulty == t]
        row = {"stratum": t.capitalize(), "n": len(g)}
        for m in methods:
            row[f"{m}_err"] = float(g[f"{m}_error"].mean()); row[f"{m}_abstain"] = float(g[f"{m}_abstain"].mean())
        rows.append(row)
    nul = err[err.is_null]
    if len(nul):
        row = {"stratum": "Null (any confident sign)", "n": len(nul)}
        for m in methods:
            row[f"{m}_err"] = float(nul[f"{m}_error"].mean()); row[f"{m}_abstain"] = float(nul[f"{m}_abstain"].mean())
        rows.append(row)
    return pd.DataFrame(rows)
