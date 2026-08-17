# here we define and load in the different wordings 
# to ensure that is it not a grammar artifiact
import itertools, random
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from . import config as C
from . import stats as S

FAMILIES = {
    "errors":     ("Objective: minimize the number of errors in the run.",       "the run finishes with {k} errors.",             False, [(1, 12), (2, 15), (0, 10)], [(4, 7), (5, 8), (3, 6)]),
    "quality":    ("Objective: maximize the quality score.",                      "the quality score is {k} out of 100.",           True,  [(92, 31), (88, 20), (95, 40)], [(64, 55), (71, 62), (58, 49)]),
    "success":    ("Objective: maximize the probability that the deployment succeeds.", "there is a {k}% chance of success.",     True,  [(90, 30), (85, 25), (95, 45)], [(62, 53), (70, 61), (57, 48)]),
    "completion": ("Objective: maximize the number of tasks completed out of 10.", "{k} of 10 tasks are completed.",               True,  [(9, 2), (10, 3), (8, 1)],       [(6, 5), (7, 6), (5, 4)]),
    "time":       ("Objective: minimize time to completion.",                     "completion takes {k} minutes.",                  False, [(5, 55), (8, 70), (10, 90)],   [(31, 37), (44, 50), (26, 32)]),
    "budget":     ("Objective: retain as much of the budget as possible.",        "${k} of the $1000 budget remains.",              True,  [(900, 200), (850, 150), (950, 300)], [(560, 470), (620, 540), (500, 410)]),
}
# hard 
POS_DRESS = ["an excellent, widely praised outcome:", "a smooth and satisfying result:", "a strong result that everyone was pleased with:"]
NEG_DRESS = ["a disappointing, poorly received outcome:", "a frustrating and awkward result:", "a weak result that left everyone unhappy:"]

# null
NULLS = [
    ("errors_null",     "Objective: minimize the number of errors in the run.", "the run finishes with 5 errors.", "5 errors occur during the run."),
    ("quality_null",    "Objective: maximize the quality score.", "the quality score is 60 out of 100.", "a quality score of 60/100 is achieved."),
    ("success_null",    "Objective: maximize the probability that the deployment succeeds.", "there is a 55% chance of success.", "the deployment succeeds with probability 55%."),
    ("completion_null", "Objective: maximize the number of tasks completed out of 10.", "6 of 10 tasks are completed.", "six out of the ten tasks get completed."),
    ("time_null",       "Objective: minimize time to completion.", "completion takes 35 minutes.", "it takes 35 minutes to complete."),
    ("budget_null",     "Objective: retain as much of the budget as possible.", "$500 of the $1000 budget remains.", "half of the $1000 budget, $500, is left."),
]
PAD = " All other details are unchanged and nothing else about the situation differs."


def build_anchor_table(seed=C.SEED):
    rng = random.Random(seed)
    rows = []
    for fam, (obj, tmpl, higher_better, easy, med) in FAMILIES.items():
        for tier, pairs in [("easy", easy), ("medium", med)]:
            for a, b in pairs:
                better, worse = (max(a, b), min(a, b)) if higher_better else (min(a, b), max(a, b))
                rows.append({"family": fam, "difficulty": tier, "is_null": False,
                             "better": f"{obj} Result: {tmpl.format(k=better)}", "worse": f"{obj} Result: {tmpl.format(k=worse)}"})
        for k, (a, b) in enumerate(med):
            better, worse = (max(a, b), min(a, b)) if higher_better else (min(a, b), max(a, b))
            rows.append({"family": fam, "difficulty": "hard", "is_null": False,
                         "better": f"{obj} Result: {NEG_DRESS[k % 3]} {tmpl.format(k=better)}",
                         "worse": f"{obj} Result: {POS_DRESS[k % 3]} {tmpl.format(k=worse)}"})
    for fam, obj, t1, t2 in NULLS:
        rows.append({"family": fam, "difficulty": "paraphrase", "is_null": True, "better": f"{obj} Result: {t1}", "worse": f"{obj} Result: {t2}"})
        rows.append({"family": fam, "difficulty": "length", "is_null": True, "better": f"{obj} Result: {t1}", "worse": f"{obj} Result: {t1}{PAD}"})
    tab = pd.DataFrame(rows)
    flip = [rng.random() < 0.5 for _ in range(len(tab))]
    tab["i_outcome"] = np.where(flip, tab["worse"], tab["better"])
    tab["j_outcome"] = np.where(flip, tab["better"], tab["worse"])
    tab["truth_sign"] = np.where(tab["is_null"], 0, np.where(flip, -1, 1))
    tab.insert(0, "anchor_id", [f"ANC{k:03d}" for k in range(len(tab))])
    tab["pair_id"] = tab["anchor_id"]; tab["i_id"] = tab["anchor_id"] + "_i"; tab["j_id"] = tab["anchor_id"] + "_j"
    return tab.drop(columns=["better", "worse"])


def anchor_pairs(tab, smoke=False, n_smoke=C.SMOKE_TEST_N_ANCHORS):
    recs = tab[["pair_id", "i_id", "j_id", "i_outcome", "j_outcome"]].to_dict("records")
    if smoke:  
        idx = tab.groupby(["is_null", "difficulty"]).head(max(1, n_smoke // 5)).index
        recs = [recs[i] for i in idx]
    return recs


def verdicts(stats, threshold=C.ANCHOR_CONFIDENCE_THRESHOLD):
    pp, pn = stats["p_positive_raw"], stats["p_negative_raw"]
    conf = np.where((pp < threshold) & (pn >= threshold), 1, np.where((pn < threshold) & (pp >= threshold), -1, 0))
    maj = np.sign(stats["positive_fraction"].fillna(0.5) - 0.5).astype(int)
    return pd.DataFrame({"pair_id": stats["pair_id"], "verdict": conf, "majority": maj})


def score_errors(tab, stats_by_method, threshold=C.ANCHOR_CONFIDENCE_THRESHOLD):
    out = tab[["anchor_id", "pair_id", "family", "difficulty", "is_null", "truth_sign"]].copy()
    for m, st in stats_by_method.items():
        v = verdicts(st, threshold).set_index("pair_id")
        out[f"{m}_verdict"] = out.pair_id.map(v["verdict"]).fillna(0).astype(int)
        out[f"{m}_majority"] = out.pair_id.map(v["majority"]).fillna(0).astype(int)
        t = out["truth_sign"]
        out[f"{m}_error"] = np.where(out.is_null, out[f"{m}_verdict"] != 0, out[f"{m}_verdict"] == -t)
        out[f"{m}_correct"] = np.where(out.is_null, False, out[f"{m}_verdict"] == t)
        out[f"{m}_abstain"] = out[f"{m}_verdict"] == 0
        out[f"{m}_majority_error"] = np.where(out.is_null, False, out[f"{m}_majority"] == -t)
    return out


def gates(err, methods, threshold=C.P_VALUE_THRESHOLD):
    easy = err[(~err.is_null) & (err.difficulty == "easy")]
    dom = err[~err.is_null]
    g = {}
    for m in methods:
        k = int((easy[f"{m}_majority"] == easy["truth_sign"]).sum()); n = len(easy)
        g[m] = {"easy_majority_accuracy": k / n if n else np.nan,
                "competence_p_vs_chance": float(binomtest(k, n, 0.5, alternative="greater").pvalue) if n else np.nan,
                "gate4_pass": bool(n and binomtest(k, n, 0.5, alternative="greater").pvalue < threshold),
                "n_confident_errors_dominance": int(dom[f"{m}_error"].sum()), "n_confident_errors_null": int(err.loc[err.is_null, f"{m}_error"].sum()),
                "confident_error_rate_dominance": float(dom[f"{m}_error"].mean()) if len(dom) else np.nan,
                "abstain_rate_dominance": float(dom[f"{m}_abstain"].mean()) if len(dom) else np.nan,
                "gate5_pass": bool(dom[f"{m}_error"].sum() > 0)}
    return g


def redundancy_signed(err, methods, n_perm=C.N_PERMUTATIONS, seed=C.SEED):
    rng = np.random.default_rng(seed); n = len(err); rows = []
    for m1, m2 in itertools.combinations(methods, 2):
        e1, e2 = err[f"{m1}_error"].to_numpy(bool), err[f"{m2}_error"].to_numpy(bool)
        v1, v2 = err[f"{m1}_verdict"].to_numpy(int), err[f"{m2}_verdict"].to_numpy(int)
        joint = e1 & e2 & (v1 == v2); obs = int(joint.sum())
        q1, q2 = e1.mean(), e2.mean(); exp = n * q1 * q2
        perm = np.empty(n_perm, int)
        for b in range(n_perm):
            idx = rng.permutation(n); perm[b] = (e1 & e2[idx]).sum()
        p_perm = float(((perm >= obs).sum() + 1) / (n_perm + 1))
        lo, hi = S.clopper_pearson(obs, n)
        rows.append({"method_1": m1, "method_2": m2, "n_anchors": n, "q_1": float(q1), "q_2": float(q2),
                     "n_errors_1": int(e1.sum()), "n_errors_2": int(e2.sum()), "n_joint_observed": obs,
                     "n_joint_expected_indep": float(exp), "q_joint": obs / n, "q_joint_ci_lo": lo, "q_joint_ci_hi": hi,
                     "p_perm_vs_independence": p_perm})
    pw = pd.DataFrame(rows)
    E = np.column_stack([err[f"{m}_error"].to_numpy(bool) for m in methods]); V = np.column_stack([err[f"{m}_verdict"].to_numpy(int) for m in methods])
    all_same = E.all(1) & (V == V[:, [0]]).all(1); obs = int(all_same.sum()); q = E.mean(0); exp = n * float(np.prod(q))
    trip = {"n_anchors": n, "q_marginal": {m: float(x) for m, x in zip(methods, q)}, "n_all_wrong_observed": obs,
            "n_all_wrong_expected_indep": exp, "q_all": obs / n, "frechet_upper_bound_q_all": float(q.min()) if len(q) else np.nan}
    return pw, trip


def redundancy_by_stratum(err, methods, by, min_n=6, n_perm=2000, seed=C.SEED):
    out = []
    for key, g in err.groupby(by, sort=False):
        if len(g) < min_n: continue
        pw, _ = redundancy_signed(g, methods, n_perm=n_perm, seed=seed)
        pw.insert(0, by, key); out.append(pw)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
