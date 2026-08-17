# load runs
import json
from pathlib import Path
import pandas as pd
from . import config as C
from . import outcomes as O


def _root(results_root):
    return Path(results_root) if results_root else C.RESULTS_ROOT


def list_runs(kind, results_root=None):
    d = _root(results_root) / C.RUN_DIRS[kind]
    return sorted(p for p in d.iterdir() if p.is_dir()) if d.exists() else []


def is_full_method_run(run_dir, method, n_pairs=None, allow_smoke=False):
    cfg = run_dir / "config.json"; f = run_dir / C.EXPORT_FILE[method]
    if not (cfg.exists() and f.exists()): return False
    if allow_smoke: return True
    if json.loads(cfg.read_text()).get("SMOKE_TEST", True): return False
    return len(pd.read_csv(f)) == (n_pairs or O.n_pairs())


def latest_full_method_run(method, results_root=None, allow_smoke=False):
    runs = [p for p in list_runs(method, results_root) if is_full_method_run(p, method, allow_smoke=allow_smoke)]
    if not runs:
        raise FileNotFoundError(f"No FULL (non-smoke, {O.n_pairs()}-pair) run for method {method} under {_root(results_root)/C.RUN_DIRS[method]}. "
                                f"Set SMOKE_TEST=False in src/config.py and re-run 01-04, or pass allow_smoke=True for a dry run.")
    return runs[-1]


def latest_full_anchor_run(results_root=None, allow_smoke=False):
    runs = [p for p in list_runs("anchors", results_root)
            if (p / "config.json").exists() and (allow_smoke or not json.loads((p / "config.json").read_text()).get("SMOKE_TEST", True))
            and (p / "anchor_redundancy_pairwise.csv").exists()]
    return runs[-1] if runs else None


def load_method_runs(frozen=None, results_root=None, allow_smoke=False):
    """frozen: dict method -> explicit run dir (or None to auto-select newest full run). allow_smoke=True for dry runs."""
    frozen = frozen or {}
    runs = {m: (Path(frozen[m]) if frozen.get(m) else latest_full_method_run(m, results_root, allow_smoke)) for m in ["A", "B", "C"]}
    for m, r in runs.items():
        if not is_full_method_run(r, m, allow_smoke=allow_smoke):
            raise RuntimeError(f"Method {m} run {r} is a smoke test or has the wrong pair count.")
    exports = {m: pd.read_csv(runs[m] / C.EXPORT_FILE[m]) for m in runs}
    cfgs = {m: json.loads((runs[m] / "config.json").read_text()) for m in runs}
    outs = {m: pd.read_csv(runs[m] / "selected_outcomes.csv") for m in runs}
    return runs, exports, cfgs, outs


def check_consistency(exports, cfgs, outs):
    need = {"pair_id", "i_id", "j_id", "i_outcome", "j_outcome", "p_positive_raw", "p_negative_raw", "n_effective"}
    for m, df in exports.items():
        miss = need - set(df.columns)
        if miss: raise ValueError(f"Method {m} export missing {miss}")
    for key in ["SEED", "N_OUTCOMES", "MODEL_ID", "N_NUISANCE_DRAWS"]:
        vals = {m: str(cfgs[m].get(key)) for m in cfgs}
        if len(set(vals.values())) != 1: raise RuntimeError(f"Config mismatch on {key}: {vals}")
    ref = outs["A"].set_index("experiment_id")["outcome"].str.strip()
    for m in ["B", "C"]:
        o = outs[m].set_index("experiment_id")["outcome"].str.strip().reindex(ref.index)
        if not ref.equals(o): raise RuntimeError(f"Outcome text differs between A and {m}: {list(ref[ref != o].index)}")
    sets = {m: set(exports[m].pair_id) for m in exports}
    if not (sets["A"] == sets["B"] == sets["C"]): raise RuntimeError(f"Pair sets differ: {sets['A'] ^ sets['B']} {sets['A'] ^ sets['C']}")
    return True


def merge_exports(exports, methods=("A", "B", "C")):
    keep = ["pair_id", "i_id", "j_id", "i_outcome", "j_outcome", "p_positive_raw", "p_negative_raw", "n_effective",
            "positive_fraction", "n_positive", "n_negative", "n_ties"]
    def slim(df, m):
        cols = [c for c in keep if c in df.columns]
        return df[cols].rename(columns={c: f"{m}_{c}" for c in cols if c != "pair_id"})
    merged = slim(exports[methods[0]], methods[0])
    for m in methods[1:]:
        merged = merged.merge(slim(exports[m], m), on="pair_id", validate="one_to_one")
    m0 = methods[0]
    for m in methods[1:]:
        for col in ["i_id", "j_id"]:
            if not (merged[f"{m0}_{col}"] == merged[f"{m}_{col}"]).all():
                raise RuntimeError(f"{col} disagrees between {m0} and {m}: pair orientation differs, signs not comparable")
        for col in ["i_outcome", "j_outcome"]:
            bad = merged[f"{m0}_{col}"].str.strip() != merged[f"{m}_{col}"].str.strip()
            if bad.any(): raise RuntimeError(f"{col} text differs between {m0} and {m} on {merged.loc[bad, 'pair_id'].tolist()}")
    merged = merged.rename(columns={f"{m0}_i_id": "i_id", f"{m0}_j_id": "j_id", f"{m0}_i_outcome": "i_outcome", f"{m0}_j_outcome": "j_outcome"})
    return merged.drop(columns=[c for c in merged.columns if any(c.startswith(f"{m}_{k}_") for m in methods[1:] for k in ("i", "j"))])
