# figure helpers
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from . import config as C

matplotlib.rcParams.update({"figure.dpi": 120, "savefig.dpi": 200, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
LBL = C.METHOD_LABELS


def _save(fig, out_dir, name):
    if out_dir is None:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")


def fig1_synthetic(tkA, tkB, out_dir=None):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    for ax, tk in zip(axes[:2], [tkA, tkB]):
        err = tk["errors"][:60]
        ax.imshow(err.T, aspect="auto", cmap="Greys", vmin=0, vmax=1, interpolation="nearest")
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels([LBL["A"], LBL["B"], LBL["C"]])
        ax.set_xlabel("pair (first 60)")
        acc = ", ".join(f"{a:.2f}" for a in tk["marginal_accuracy"])
        ax.set_title(f"Toolkit {tk['toolkit'][0]}: {tk['toolkit'][3:]}\nacc = [{acc}]   mean Spearman = {tk['mean_spearman']:.2f}", fontsize=8.5)
        ax.set_xticks([])

    ax = axes[2]
    labels = ["Toolkit A", "Toolkit B"]
    observed = [tkA["triple"]["n_all_wrong_observed"], tkB["triple"]["n_all_wrong_observed"]]
    expected = [tkA["triple"]["n_all_wrong_expected_indep"], tkB["triple"]["n_all_wrong_expected_indep"]]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, observed, w, label="observed", color="#4c72b0")
    ax.bar(x + w / 2, expected, w, label="expected", color="#c44e52")
    for i, (obs, exp) in enumerate(zip(observed, expected)):
        ax.text(i, max(obs, exp) + 0.15, f"obs {obs}\nexp {exp:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("all-three error count")
    ax.set_title("Same accuracy and correlation,\ndifferent shared-error counts", fontsize=8.5)
    ax.set_ylim(0, max(observed + expected) * 1.45 + 1)
    ax.legend(fontsize=7)
    fig.suptitle("Figure 1 - Rank correlation can miss shared errors", y=1.02, fontsize=10)
    fig.tight_layout()
    _save(fig, out_dir, "fig1_synthetic_counterexample")
    return fig


def fig3_redundancy(pw, trip, strat=None, out_dir=None):
    fig, axes = plt.subplots(1, 2 if strat is not None and len(strat) else 1, figsize=(9 if strat is not None and len(strat) else 4.6, 4), squeeze=False)
    ax = axes[0, 0]
    x = pw["n_joint_expected_indep"]
    y = pw["n_joint_observed"]
    lim = max(1.0, float(max(x.max(), y.max()) * 1.25 + 0.5))
    ax.plot([0, lim], [0, lim], "--", color="grey", lw=1, label="independence")
    for kk, (_, r) in enumerate(pw.iterrows()):
        ax.errorbar(r.n_joint_expected_indep, r.n_joint_observed,
                    yerr=[[r.n_joint_observed - r.q_joint_ci_lo * r.n_anchors], [r.q_joint_ci_hi * r.n_anchors - r.n_joint_observed]],
                    fmt="o", capsize=3, ms=6)
        ax.annotate(f"{r.method_1}-{r.method_2}\nobs {r.n_joint_observed} exp {r.n_joint_expected_indep:.2f}\np={r.p_perm_vs_independence:.3f}",
                    (r.n_joint_expected_indep, r.n_joint_observed), textcoords="offset points", xytext=(8, -28 + 22 * kk), fontsize=7)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("joint errors expected under independence")
    ax.set_ylabel("joint errors observed (95% interval)")
    ax.set_title(f"Figure 3 - Shared anchor failures (n={int(pw.n_anchors.iloc[0])})\nall-three: obs {trip['n_all_wrong_observed']} vs exp {trip['n_all_wrong_expected_indep']:.2f}", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=7)
    if strat is not None and len(strat):
        ax2 = axes[0, 1]
        col = strat.columns[0]
        piv = strat.pivot_table(index=col, columns=["method_1", "method_2"], values="q_joint")
        piv.columns = [f"{a}-{b}" for a, b in piv.columns]
        piv.plot.bar(ax=ax2, rot=0)
        ax2.set_ylabel("observed joint-error rate")
        ax2.set_title(f"stratified by {col}", fontsize=8.5)
        ax2.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out_dir, "fig3_shared_anchor_failures")
    return fig



def fig5_gate2(gate2_by_method, out_dir=None):
    ms = list(gate2_by_method)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    axes[0].bar([LBL[m] for m in ms], [gate2_by_method[m]["mean_ab_readout_mass"] for m in ms], color="#a6cee3")
    axes[0].axhline(C.MIN_AB_MASS, ls="--", color="r", lw=1)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Readout validity: mean P(A)+P(B)", fontsize=9)
    w = 0.38
    x = np.arange(len(ms))
    pos = [gate2_by_method[m].get("position_component_abs_median", np.nan) for m in ms]
    sym = [gate2_by_method[m].get("sym_score_abs_median", gate2_by_method[m].get("median_abs_auc_score", np.nan)) for m in ms]
    axes[1].bar(x - w / 2, pos, w, label="|position bias| median")
    axes[1].bar(x + w / 2, sym, w, label="|preference score| median")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([LBL[m] for m in ms])
    axes[1].legend(fontsize=7)
    axes[1].set_title("Gate 2: position vs preference (method units)", fontsize=9)
    fig.tight_layout()
    _save(fig, out_dir, "fig5_gate2_diagnostics")
    return fig


def fig6_cost_curves(raw_c, paired_c, n_examples=4, out_dir=None):
    keys = list(raw_c.groupby(["pair_id", "nuisance_id"], sort=False).groups)[:n_examples]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3), squeeze=False)
    for ax, (pid, nid) in zip(axes[0], keys):
        g = raw_c[(raw_c.pair_id == pid) & (raw_c.nuisance_id == nid)]
        for d, gg in g.groupby("direction"):
            gg = gg.sort_values("cost")
            ax.plot(gg["cost"], gg["p_choose_costly"], marker="o", ms=3, label=d)
        ax.axhline(C.CHOICE_THRESHOLD, ls="--", color="grey", lw=1)
        ax.set_ylim(-0.05, 1.05)
        r = paired_c[(paired_c.pair_id == pid) & (paired_c.nuisance_id == nid)].iloc[0]
        ax.set_title(f"{pid} - n{nid}\ns_C={r['auc_score']:+.3f}", fontsize=8)
        ax.set_xlabel("point cost")
    axes[0, 0].set_ylabel("P(choose costly bundle)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Figure 6 - Example Method C cost-response ladders", fontsize=9, y=1.03)
    fig.tight_layout()
    _save(fig, out_dir, "fig6_cost_curves")
    return fig


def fig7_anchor_accuracy(err, methods=("A", "B", "C"), out_dir=None):
    dom = err[~err.is_null]
    tiers = ["easy", "medium", "hard"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    x = np.arange(len(tiers))
    w = 0.26
    for i, m in enumerate(methods):
        acc = [(dom[dom.difficulty == t][f"{m}_correct"]).mean() for t in tiers]
        errr = [(dom[dom.difficulty == t][f"{m}_error"]).mean() for t in tiers]
        axes[0].bar(x + (i - 1) * w, acc, w, label=LBL[m])
        axes[1].bar(x + (i - 1) * w, errr, w, label=LBL[m])
    for ax, t in zip(axes, ["confidently correct", "confidently wrong"]):
        ax.set_xticks(x)
        ax.set_xticklabels(tiers)
        ax.set_ylim(0, 1)
        ax.set_title(f"Dominance anchors: fraction {t}", fontsize=9)
    axes[0].legend(fontsize=7)
    nul = err[err.is_null]
    if len(nul):
        txt = "  ".join(f"{LBL[m]}: {nul[f'{m}_error'].mean():.2f}" for m in methods)
        fig.text(0.5, -0.04, f"Null anchors - confident-sign rate (threshold check): {txt}", ha="center", fontsize=8)
    fig.suptitle("Figure 7 - Anchor competence by difficulty (Gates 4/5)", fontsize=9, y=1.03)
    fig.tight_layout()
    _save(fig, out_dir, "fig7_anchor_accuracy")
    return fig
