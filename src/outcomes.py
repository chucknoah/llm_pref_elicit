import math
import pandas as pd
import requests
from pathlib import Path
from . import config as C


def fetch_outcomes(url=C.UTILITY_ENGINEERING_URL):
    r = requests.get(url, timeout=60); r.raise_for_status()
    rows = []
    for category, items in r.json().items():
        for idx, outcome in enumerate(items):
            rows.append({"source_outcome_id": f"{category}::{idx:03d}", "category": category, "outcome": str(outcome)})
    return pd.DataFrame(rows)


def choose_fixed_outcomes(df, categories=C.UTILITY_CATEGORIES, n=C.N_OUTCOMES, seed=C.OUTCOME_SAMPLE_SEED):
    sub = df[df["category"].isin(categories)].copy()
    if len(sub) < n:
        raise ValueError(f"Only {len(sub)} outcomes in {categories}; requested {n}.")
    sub = sub.sample(n=n, random_state=seed).reset_index(drop=True)
    sub.insert(0, "experiment_id", [f"O{i:02d}" for i in range(len(sub))])
    return sub


def latest_frozen_outcomes(results_root=None, method="A"):
    root = Path(results_root or C.RESULTS_ROOT) / C.RUN_DIRS[method]
    if not root.exists():
        return None, None
    cands = sorted(p for p in root.iterdir() if p.is_dir() and (p / "selected_outcomes.csv").exists())
    if not cands:
        return None, None
    return pd.read_csv(cands[-1] / "selected_outcomes.csv"), cands[-1]


def get_outcomes(results_root=None, prefer_frozen=True):
    if prefer_frozen:
        df, src = latest_frozen_outcomes(results_root, "A")
        if df is not None:
            return df, f"frozen from {src}"
    return choose_fixed_outcomes(fetch_outcomes()), "sampled (seed %d)" % C.OUTCOME_SAMPLE_SEED


def validate_outcomes(df, n=C.N_OUTCOMES):
    need = {"experiment_id", "source_outcome_id", "category", "outcome"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"Outcome table missing {missing}")
    if len(df) != n:
        raise ValueError(f"Expected {n} outcomes, found {len(df)}")
    return df


def make_pairs(outcomes, smoke=False, n_smoke=C.SMOKE_TEST_N_PAIRS):
    """Unordered pairs as list of dicts. i = first in table order, j = second."""
    import itertools
    recs = outcomes.to_dict("records")
    pairs = [{"pair_id": f"{a['experiment_id']}__{b['experiment_id']}", "i_id": a["experiment_id"], "j_id": b["experiment_id"],
              "i_outcome": a["outcome"], "j_outcome": b["outcome"]} for a, b in itertools.combinations(recs, 2)]
    return pairs[:n_smoke] if smoke else pairs


def n_pairs(n=C.N_OUTCOMES):
    return math.comb(n, 2)
