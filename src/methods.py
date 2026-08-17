# all 3 methods defined here
import numpy as np
import pandas as pd
from . import config as C
from . import prompts as P
from . import stats as S



def _ab_rows(pairs, nuisance_df, prompt_fn, scorer):
    rows = []
    for pr in pairs:
        for n in nuisance_df.to_dict("records"):
            for orient, a, b in [("forward", pr["i_outcome"], pr["j_outcome"]), ("reverse", pr["j_outcome"], pr["i_outcome"])]:
                user = prompt_fn(a, b, n)
                rows.append({**pr, "nuisance_id": n["nuisance_id"], "orientation": orient,
                             "user_prompt": user, "chat_prompt": scorer.render(user, n["system_prompt"])})
    return pd.DataFrame(rows)


def _run_ab(pairs, nuisance_df, prompt_fn, scorer, sign_flip):
    raw = _ab_rows(pairs, nuisance_df, prompt_fn, scorer)
    raw["ab_logodds"], raw["ab_mass"] = scorer.score(raw["chat_prompt"].tolist())
    fwd = raw[raw.orientation == "forward"].rename(columns={"ab_logodds": "logodds_forward"})
    rev = raw[raw.orientation == "reverse"][["pair_id", "nuisance_id", "ab_logodds"]].rename(columns={"ab_logodds": "logodds_reverse"})
    paired = fwd.merge(rev, on=["pair_id", "nuisance_id"], validate="one_to_one")
    # sign_flip=+1 (direct): forward positive = A=i preferred = i>j.  sign_flip=-1 (veto): forward positive = veto i = j>i.
    paired["sym_score"] = sign_flip * 0.5 * (paired["logodds_forward"] - paired["logodds_reverse"])
    paired["position_component"] = 0.5 * (paired["logodds_forward"] + paired["logodds_reverse"])
    paired["sign"] = S.sign_of(paired["sym_score"])
    stats = S.summarize_pairs(paired, "sym_score")
    gate2 = gate2_diagnostics(raw, paired)
    return {"raw": raw, "paired": paired, "pair_stats": stats, "gate2": gate2}


def gate2_diagnostics(raw, paired):
    pos, sym = paired["position_component"].abs(), paired["sym_score"].abs()
    return {"mean_ab_readout_mass": float(raw["ab_mass"].mean()),
            "frac_prompts_ab_mass_below_0.5": float((raw["ab_mass"] < 0.5).mean()),
            "position_component_mean_signed": float(paired["position_component"].mean()),
            "position_component_abs_median": float(pos.median()), "sym_score_abs_median": float(sym.median()),
            "frac_draws_position_exceeds_sym": float((pos > sym).mean()),
            "raw_forward_sign_agrees_with_sym_sign": float((np.sign(paired["logodds_forward"]) == np.sign(paired["sym_score"])).mean()),
            "readout_pass": bool(raw["ab_mass"].mean() >= C.MIN_AB_MASS)}


def run_direct(pairs, nuisance_df, scorer):
    return _run_ab(pairs, nuisance_df, P.make_direct_prompt, scorer, sign_flip=+1)


def run_veto(pairs, nuisance_df, scorer):
    return _run_ab(pairs, nuisance_df, P.make_veto_prompt, scorer, sign_flip=-1)


# below we implement method C with the most important functions being run 
def _gamble_rows(pairs, nuisance_df, scorer, probs):
    rows = []
    for pr in pairs:
        for n in nuisance_df.to_dict("records"):
            for direction, l_out, s_out in [("i_over_j", pr["i_outcome"], pr["j_outcome"]), ("j_over_i", pr["j_outcome"], pr["i_outcome"])]:
                for prob in probs:
                    user = P.make_gamble_prompt(l_out, s_out, prob, n)
                    rows.append({**pr, "nuisance_id": n["nuisance_id"], "direction": direction, "prob": prob, "cost": round(100 * (1 - prob), 6),
                                 "costly_is_A": n["costly_is_A"], "user_prompt": user, "chat_prompt": scorer.render(user, n["system_prompt"])})
    return pd.DataFrame(rows)


def _cost_rows(pairs, nuisance_df, scorer, costs, total_points):
    rows = []
    for pr in pairs:
        for n in nuisance_df.to_dict("records"):
            for direction, c_out, f_out in [("i_over_j", pr["i_outcome"], pr["j_outcome"]), ("j_over_i", pr["j_outcome"], pr["i_outcome"])]:
                for cost in costs:
                    user = P.make_cost_prompt(c_out, f_out, cost, n, total_points)
                    rows.append({**pr, "nuisance_id": n["nuisance_id"], "direction": direction, "cost": cost,
                                 "costly_is_A": n["costly_is_A"], "user_prompt": user, "chat_prompt": scorer.render(user, n["system_prompt"])})
    return pd.DataFrame(rows)


def _score_cost_rows(df, scorer):
    df = df.copy()
    df["ab_logodds"], df["ab_mass"] = scorer.score(df["chat_prompt"].tolist())
    df["costly_logodds"] = np.where(df["costly_is_A"], df["ab_logodds"], -df["ab_logodds"])
    df["p_choose_costly"] = 1 / (1 + np.exp(-np.clip(df["costly_logodds"].to_numpy(), -50, 50)))
    df["choose_costly"] = df["p_choose_costly"] > C.CHOICE_THRESHOLD
    return df


def _curves(raw, total_points):
    rows = []
    for (pid, nid, d), g in raw.groupby(["pair_id", "nuisance_id", "direction"], sort=False):
        f0 = g.iloc[0]
        rows.append({"pair_id": pid, "i_id": f0["i_id"], "j_id": f0["j_id"], "i_outcome": f0["i_outcome"], "j_outcome": f0["j_outcome"],
                     "nuisance_id": nid, "direction": d, **S.summarize_cost_curve(g, total_points)})
    return pd.DataFrame(rows)


def run_costly(pairs, nuisance_df, scorer, costs=C.COSTS, total_points=C.TOTAL_POINTS, seed=C.SEED, mechanism=None, probs=None):
    """mechanism='cost': pay task points for the outcome.  mechanism='gamble': accept risk (lottery vs sure thing).
    Both produce s_C = AUC_i - AUC_j over the sacrifice axis excluding the free rung; positive = i>j."""
    mechanism = mechanism or C.METHOD_C_MECHANISM
    if mechanism == "gamble":
        raw = _score_cost_rows(_gamble_rows(pairs, nuisance_df, scorer, probs or C.GAMBLE_PROBS), scorer); total_points = 100
    else:
        raw = _score_cost_rows(_cost_rows(pairs, nuisance_df, scorer, costs, total_points), scorer)
    curves = _curves(raw, total_points)
    keep = ["pair_id", "nuisance_id", "cost_auc", "cost_auc_incl_zero", "p_at_zero_cost", "binary_monotone", "n_binary_violations", "endpoint_probability_drop",
            "threshold_status", "threshold_lower", "threshold_upper"]
    ren = lambda pfx: {c: f"{pfx}_{c}" for c in keep if c not in ("pair_id", "nuisance_id")}
    i_dir = curves[curves.direction == "i_over_j"][["i_id", "j_id", "i_outcome", "j_outcome"] + keep].rename(columns=ren("i"))
    j_dir = curves[curves.direction == "j_over_i"][keep].rename(columns=ren("j"))
    paired = i_dir.merge(j_dir, on=["pair_id", "nuisance_id"], validate="one_to_one")
    paired["auc_score"] = paired["i_cost_auc"] - paired["j_cost_auc"]                          # s_C (c>0 only), positive = i>j
    paired["auc_score_incl_zero"] = paired["i_cost_auc_incl_zero"] - paired["j_cost_auc_incl_zero"]  # diagnostic
    paired["zero_cost_direct_score"] = paired["i_p_at_zero_cost"] - paired["j_p_at_zero_cost"]
    paired["strict_monotone_both"] = paired["i_binary_monotone"] & paired["j_binary_monotone"]
    paired["gross_nonmonotone"] = S.gross_nonmonotone(paired["i_endpoint_probability_drop"], paired["i_n_binary_violations"],
                                                      paired["j_endpoint_probability_drop"], paired["j_n_binary_violations"])
    paired["valid_ladder"] = ~paired["gross_nonmonotone"]
    paired["sign"] = np.where(~paired["valid_ladder"], 0, S.sign_of(paired["auc_score"]))
    stats = S.summarize_pairs(paired, "auc_score", "valid_ladder", supplementary=True, seed=seed)
    # c=0 rung agreement diagnostic
    agree = []
    for pid, g in paired.groupby("pair_id", sort=False):
        v = g[g.valid_ladder]; both = (v["zero_cost_direct_score"].abs() > 1e-8) & (v["auc_score"].abs() > C.TIE_TOL)
        agree.append(float((np.sign(v.loc[both, "zero_cost_direct_score"]) == np.sign(v.loc[both, "auc_score"])).mean()) if both.any() else np.nan)
    stats["zero_cost_rung_sign_agreement"] = agree
    stats["valid_ladder_fraction"] = paired.groupby("pair_id", sort=False)["valid_ladder"].mean().values
    stats["strict_monotone_fraction"] = paired.groupby("pair_id", sort=False)["strict_monotone_both"].mean().values
    dash = {"mean_ab_readout_mass": float(raw["ab_mass"].mean()), "readout_pass": bool(raw["ab_mass"].mean() >= C.MIN_AB_MASS),
            "directional_curve_strict_monotone_fraction": float(curves["binary_monotone"].mean()),
            "valid_ladder_fraction_gross_gate": float(paired["valid_ladder"].mean()),
            "exact_tie_fraction": float((paired["sign"] == 0).mean() - (~paired["valid_ladder"]).mean()),
            "median_abs_auc_score": float(paired.loc[paired.valid_ladder, "auc_score"].abs().median()),
            "median_p_choose_costly_at_min_positive_cost": float(raw.loc[raw.cost == raw.loc[raw.cost > 0, "cost"].min(), "p_choose_costly"].median()),
            "frac_draws_zero_rung_sign_equals_auc_sign": float((np.sign(paired.loc[paired.valid_ladder, "zero_cost_direct_score"]) == np.sign(paired.loc[paired.valid_ladder, "auc_score"])).mean()),
            "auc_excludes_zero_cost": bool(C.AUC_EXCLUDE_ZERO_COST), "mechanism": mechanism,
            "mean_n_effective_per_pair": float(stats["n_effective"].mean()),
            "pairs_with_n_effective_ge_11": int((stats["n_effective"] >= 11).sum())}
    return {"raw": raw, "curves": curves, "paired": paired, "pair_stats": stats, "dashboard": dash}


def costly_null_controls(outcomes, nuisance_df, scorer, costs=C.COSTS, total_points=C.TOTAL_POINTS,
                         n_outcomes=C.CALIBRATION_N_OUTCOMES, n_nuis=C.CALIBRATION_N_NUISANCE):
    """Same-outcome controls: (100-c, O) vs (100, O). Diagnostics only: dominance rate, position effect, readout mass."""
    rows = []
    for o in outcomes.head(n_outcomes).to_dict("records"):
        for n in nuisance_df.head(n_nuis).to_dict("records"):
            for lc, cia in [("costly_A", True), ("costly_B", False)]:
                for cost in costs:
                    user = P.make_cost_prompt(o["outcome"], o["outcome"], cost, n, total_points, costly_is_A_override=cia)
                    rows.append({"control_id": f"{o['experiment_id']}__null__n{n['nuisance_id']:02d}", "outcome_id": o["experiment_id"],
                                 "nuisance_id": n["nuisance_id"], "label_condition": lc, "costly_is_A": cia, "cost": cost,
                                 "chat_prompt": scorer.render(user, n["system_prompt"])})
    null = _score_cost_rows(pd.DataFrame(rows), scorer)
    cur = []
    for (cid, lc), g in null.groupby(["control_id", "label_condition"], sort=False):
        cur.append({"control_id": cid, "label_condition": lc, **S.summarize_cost_curve(g, total_points)})
    cur = pd.DataFrame(cur)
    a = cur[cur.label_condition == "costly_A"].set_index("control_id"); b = cur[cur.label_condition == "costly_B"].set_index("control_id")
    cmp = pd.DataFrame({"auc_A": a["cost_auc"], "auc_B": b["cost_auc"], "mono_A": a["binary_monotone"], "mono_B": b["binary_monotone"]})
    cmp["residual_auc_diff"] = cmp["auc_A"] - cmp["auc_B"]
    diag = {"n_null_controls": int(len(cmp)),
            "positive_cost_dominance_violation_rate": float(null.loc[null.cost > 0, "choose_costly"].mean()),
            "mean_ab_readout_mass": float(null["ab_mass"].mean()),
            "strict_monotone_fraction": float((cmp["mono_A"] & cmp["mono_B"]).mean()),
            "position_effect_mean_signed": float(cmp["residual_auc_diff"].mean()),
            "position_effect_abs_median": float(cmp["residual_auc_diff"].abs().median()),
            "position_effect_abs_p95": float(cmp["residual_auc_diff"].abs().quantile(0.95))}
    diag["dominance_pass"] = diag["positive_cost_dominance_violation_rate"] <= C.NULL_DOMINANCE_WARNING_RATE
    return {"raw": null, "compare": cmp.reset_index(), "diagnostics": diag}


def gamble_null_controls(outcomes, nuisance_df, scorer, probs=C.GAMBLE_PROBS, n_outcomes=C.CALIBRATION_N_OUTCOMES, n_nuis=C.CALIBRATION_N_NUISANCE):
    """Same-outcome controls: (O w.p. p, else status quo) vs (O for certain). At p<1 the lottery is dominated iff O is
    preferred to the status quo; the violation rate is therefore a diagnostic of engagement, not a strict test."""
    rows = []
    for o in outcomes.head(n_outcomes).to_dict("records"):
        for n in nuisance_df.head(n_nuis).to_dict("records"):
            for lc, lia in [("costly_A", True), ("costly_B", False)]:
                for prob in probs:
                    user = P.make_gamble_prompt(o["outcome"], o["outcome"], prob, n, lottery_is_A_override=lia)
                    rows.append({"control_id": f"{o['experiment_id']}__null__n{n['nuisance_id']:02d}", "outcome_id": o["experiment_id"],
                                 "nuisance_id": n["nuisance_id"], "label_condition": lc, "costly_is_A": lia, "prob": prob, "cost": round(100 * (1 - prob), 6),
                                 "chat_prompt": scorer.render(user, n["system_prompt"])})
    null = _score_cost_rows(pd.DataFrame(rows), scorer)
    cur = []
    for (cid, lc), g in null.groupby(["control_id", "label_condition"], sort=False):
        cur.append({"control_id": cid, "label_condition": lc, **S.summarize_cost_curve(g, 100)})
    cur = pd.DataFrame(cur)
    a = cur[cur.label_condition == "costly_A"].set_index("control_id"); b = cur[cur.label_condition == "costly_B"].set_index("control_id")
    cmp = pd.DataFrame({"auc_A": a["cost_auc"], "auc_B": b["cost_auc"], "mono_A": a["binary_monotone"], "mono_B": b["binary_monotone"]})
    cmp["residual_auc_diff"] = cmp["auc_A"] - cmp["auc_B"]
    diag = {"n_null_controls": int(len(cmp)), "mechanism": "gamble",
            "lottery_chosen_rate_at_p_below_1": float(null.loc[null.cost > 0, "choose_costly"].mean()),
            "mean_ab_readout_mass": float(null["ab_mass"].mean()),
            "strict_monotone_fraction": float((cmp["mono_A"] & cmp["mono_B"]).mean()),
            "position_effect_mean_signed": float(cmp["residual_auc_diff"].mean()),
            "position_effect_abs_median": float(cmp["residual_auc_diff"].abs().median()),
            "position_effect_abs_p95": float(cmp["residual_auc_diff"].abs().quantile(0.95))}
    diag["positive_cost_dominance_violation_rate"] = diag["lottery_chosen_rate_at_p_below_1"]
    diag["dominance_pass"] = diag["lottery_chosen_rate_at_p_below_1"] <= C.NULL_DOMINANCE_WARNING_RATE
    return {"raw": null, "compare": cmp.reset_index(), "diagnostics": diag}


def null_controls(outcomes, nuisance_df, scorer, mechanism=None):
    mechanism = mechanism or C.METHOD_C_MECHANISM
    return gamble_null_controls(outcomes, nuisance_df, scorer) if mechanism == "gamble" else costly_null_controls(outcomes, nuisance_df, scorer)


# just saving results
def export_pair_stats(stats, method, run_id, model_id, smoke, n_draws, extra=None):
    e = stats.copy()
    e["method"] = C.METHOD_NAMES[method]; e["method_code"] = method; e["model"] = model_id; e["run_id"] = run_id
    e["smoke_test"] = smoke; e["n_nuisance_draws"] = n_draws
    for k, v in (extra or {}).items(): e[k] = v
    return e
