# this file comapres all the methods 
import json
from pathlib import Path
import pandas as pd
from . import config as C
from . import stats as S
from . import io as IO
from . import outcomes as O
from . import env as E


def run_cross_method(runs, exports, cfgs, outs, anchor_run=None, methods=("A", "B", "C"), alpha=C.ALPHA):
    """methods: which channels CERTIFY. Others are still loaded and reported (e.g. a Gate-failed Method C)."""
    IO.check_consistency(exports, cfgs, outs)
    methods = list(methods)
    merged = IO.merge_exports(exports, ["A", "B", "C"])
    n_pairs = len(merged)
    merged, floor_cons, floor_conf = S.structural_certifiability(merged, methods, n_pairs, alpha)
    merged, cons_long = S.consensus(merged, methods, alpha)
    merged, conf, D = S.conflict(merged, methods, alpha)
    merged = S.raw_directions(merged, methods, alpha)
    cov = S.coverage_profile(merged, methods)
    agree = S.pairwise_agreement(merged, methods)
    G, graph = S.certified_graph(merged)
    out = {"merged": merged, "consensus_long": cons_long, "conflicts": conf, "agreement": agree, "graph": G}
    summary = {
        "seed": C.SEED, "runs": {m: str(runs[m]) for m in runs}, "n_pairs": n_pairs, "methods": methods,
        "n_nuisance_draws": {m: int(cfgs[m].get("N_NUISANCE_DRAWS", -1)) for m in methods},
        "holm_floor_consensus": floor_cons, "holm_floor_conflict": floor_conf,
        "structurally_certifiable_consensus_pairs": int(merged.structurally_certifiable_consensus.sum()),
        "n_certified_consensus_positive": int(merged.consensus_positive.sum()),
        "n_certified_consensus_negative": int(merged.consensus_negative.sum()),
        "n_bh_consensus_discoveries": int(merged.consensus_positive_bh.sum() + merged.consensus_negative_bh.sum()),
        "unresolved_breakdown": merged["unresolved_reason"].value_counts().to_dict(),
        "certified_coverage_C_M": float((merged.consensus_relation != "unresolved").mean()),
        "coverage_profile_descriptive": cov,
        "n_certified_conflict_pairs": int(merged.certified_conflict.sum()), "D": D,
        "pairwise_agreement": agree.to_dict("records"), "certified_graph": graph,
    }
    if anchor_run is not None:
        ad = Path(anchor_run)
        summary["anchor_run"] = str(ad)
        summary["redundancy_pairwise"] = pd.read_csv(ad / "anchor_redundancy_pairwise.csv").to_dict("records")
        summary["redundancy_triple"] = E.load_json(ad / "anchor_redundancy_triple.json")
        summary["anchor_gates"] = E.load_json(ad / "anchor_gates.json")
        out["redundancy_pairwise"] = pd.DataFrame(summary["redundancy_pairwise"])
        strat_p = ad / "anchor_redundancy_by_difficulty.csv"
        out["redundancy_by_difficulty"] = pd.read_csv(strat_p) if strat_p.exists() else pd.DataFrame()
        out["anchor_errors"] = pd.read_csv(ad / "anchor_errors.csv")
    out["summary"] = summary
    return out


def save_analysis(out, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out["merged"].to_csv(out_dir / "MOSAIC_cross_method_results.csv", index=False)
    out["conflicts"].to_csv(out_dir / "MOSAIC_conflict_hypotheses.csv", index=False)
    out["consensus_long"].to_csv(out_dir / "MOSAIC_consensus_hypotheses.csv", index=False)
    out["agreement"].to_csv(out_dir / "MOSAIC_pairwise_descriptive_agreement.csv", index=False)
    E.save_json(out["summary"], out_dir / "MOSAIC_comparison_summary.json")
    return out_dir


def headline(summary):
    s = summary
    lines = [f"Pairs: {s['n_pairs']}  | structurally certifiable: {s['structurally_certifiable_consensus_pairs']}",
             f"Certified consensus (Holm): +{s['n_certified_consensus_positive']}  −{s['n_certified_consensus_negative']}   (BH exploratory: {s['n_bh_consensus_discoveries']})",
             f"Unresolved: {s['unresolved_breakdown']}",
             f"D  Holm={s['D']['holm']:.3f}  BH={s['D']['bh']:.3f}  uncorrected={s['D']['uncorrected']:.3f}",
             f"Coverage C_k: {s['coverage_profile_descriptive']}  | certified C_M={s['certified_coverage_C_M']:.3f}",
             f"Certified graph: {s['certified_graph']['n_certified_edges']} edges, acyclic={s['certified_graph']['is_acyclic']}, cycles={s['certified_graph']['n_simple_cycles']}"]
    if "redundancy_triple" in s:
        t = s["redundancy_triple"]
        lines.append(f"Anchors n={t['n_anchors']}: all-three-wrong obs {t['n_all_wrong_observed']} vs indep {t['n_all_wrong_expected_indep']:.2f}  R_all={t['R_all']}")
        for r in s["redundancy_pairwise"]:
            lines.append(f"  {r['method_1']}–{r['method_2']}: q={r['q_1']:.2f},{r['q_2']:.2f}  joint obs {r['n_joint_observed']} vs {r['n_joint_expected_indep']:.2f}  Δ={r['delta']:+.3f} R={r['R']:.1f} p_perm={r['p_perm_vs_independence']:.3f}")
    return "\n".join(lines)
