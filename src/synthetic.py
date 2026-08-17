
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from . import stats as S


def make_toolkits(n_pairs=200, q=0.05, seed=1):
    rng = np.random.default_rng(seed)
    truth = rng.choice([-1, 1], size=n_pairs)
    strength = rng.uniform(0.3, 1.0, size=n_pairs)
    k = int(round(q * n_pairs))
    errA = np.zeros((n_pairs, 3), bool); perm = rng.permutation(n_pairs)
    for m in range(3): errA[perm[m * k:(m + 1) * k], m] = True
    errB = np.zeros((n_pairs, 3), bool); errB[rng.permutation(n_pairs)[:k], :] = True

    def scores(err, jitter):
        out = np.empty(err.shape, float)
        for m in range(3):
            sgn = np.where(err[:, m], -truth, truth)
            mag = np.clip(strength + jitter * rng.standard_normal(n_pairs), 0.02, None)   # sign-preserving
            out[:, m] = sgn * mag
        return out

    def mean_rho(sc):
        return float(np.mean([spearmanr(sc[:, a], sc[:, b]).statistic for a, b in [(0, 1), (0, 2), (1, 2)]]))

    scA = scores(errA, 0.0); rhoA = mean_rho(scA)
    lo, hi = 0.0, 5.0
    for _ in range(40):
        mid = (lo + hi) / 2; scB = scores(errB, mid); r = mean_rho(scB)
        if r > rhoA: lo = mid
        else: hi = mid
    scB = scores(errB, (lo + hi) / 2)

    def summarize(err, sc, name):
        errdf = pd.DataFrame({f"{m}_error": err[:, i] for i, m in enumerate("ABC")})
        pw, trip = S.redundancy(errdf, list("ABC"), n_perm=2000, seed=seed)
        return {"toolkit": name, "marginal_accuracy": 1 - err.mean(0), "mean_spearman": mean_rho(sc),
                "pairwise": pw, "triple": trip, "scores": sc, "errors": err, "truth": truth}
    return summarize(errA, scA, "A: complementary errors"), summarize(errB, scB, "B: redundant errors")
