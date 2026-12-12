"""Step 4, resampling and frequency curves (RainyDay_Py3.py 1729-1790, 2211-2260, 2331-2337, 2484-2493); logic unchanged from RDSST.
For each of n_years synthetic years x n_realizations:  k ~ Poisson(rate); k storms drawn with replacement; each placed by the sampler;
annual maximum = largest watershed mean (0 if k = 0). Sorted ascending, rank i has ARI N / (N - i). Direct and iso share the draws."""
from __future__ import annotations

import numpy as np
import pandas as pd


class Sampler:
    """'uniform': any valid anchor, equally likely.  'home': the watershed's own anchor (no transposition: the W-home control)."""

    def __init__(self, kind, valid, home=None):
        self.kind = kind
        self.shape = valid.shape
        self.idx = np.flatnonzero(np.asarray(valid, bool).ravel())
        self.home = None if home is None else int(home[0] * valid.shape[1] + home[1])
        if kind not in ("uniform", "home"):
            raise ValueError(f"unknown placement {kind!r}")

    def draw(self, rng, n):
        if self.kind == "home":
            return np.full(n, self.home, dtype=np.int64)
        return self.idx[rng.integers(0, len(self.idx), size=n)]


def rate_years(catalog, record_years, rule="catalog"):
    return int(len(record_years)) if rule == "record" else int(catalog.table.year.nunique())


def annual_maxima(counts, vals):
    flat = counts.ravel()
    starts = np.cumsum(flat) - flat
    am = np.zeros(flat.size, dtype=np.float32)
    ne = flat > 0
    if vals.size:
        am[ne] = np.fmax.reduceat(vals, starts[ne])
    return am.reshape(counts.shape)


def run_sst(maps, sampler, rate, nsim, nreal, rng, methods, pool=None, chunk=20, keep_draws=False):
    """{method: (nsim, nreal) sorted annual maxima}, info. keep_draws=True also returns the first realization's raw draws (for plots)."""
    nst = next(iter(maps.maps.values())).shape[0]
    pool = np.arange(nst) if pool is None else np.asarray(pool, dtype=np.int64)
    out = {m: np.empty((nsim, nreal), dtype=np.float32) for m in methods}
    zero, total, draws = 0, 0, None
    for c0 in range(0, nreal, chunk):
        nr = min(chunk, nreal - c0)
        counts = rng.poisson(rate, size=(nsim, nr))
        M = int(counts.sum())
        st = pool[rng.integers(0, len(pool), size=M)]
        an = sampler.draw(rng, M)
        for m in methods:
            out[m][:, c0:c0 + nr] = np.sort(annual_maxima(counts, maps.get(m)[st, an]), axis=0)
        if keep_draws and c0 == 0:
            draws = {"counts": counts[:, 0].copy(), "storm": st, "anchor": an, "n_first": int(counts[:, 0].sum())}
        zero += int((counts == 0).sum())
        total += M
    info = {"rate": float(rate), "mean_storms_per_year": total / (nsim * nreal), "share_years_without_storm": zero / (nsim * nreal)}
    return (out, info, draws) if keep_draws else (out, info)


def return_periods(nsim):
    return nsim / (nsim - np.arange(nsim))


def levels_table(sortrain, levels):
    nsim = sortrain.shape[0]
    rp = return_periods(nsim)
    rows = []
    for L in levels:
        i = int(np.abs(rp - L).argmin())
        col = sortrain[i]
        rows.append({"ARI": float(L), "ari_used": float(rp[i]), "mean": float(col.mean()), "min": float(col.min()), "max": float(col.max())})
    return pd.DataFrame(rows)


def bootstrap_years(maps, sampler, catalog, record_years, n_boot, nsim, levels, rng, methods):
    """Year bootstrap (not in RainyDay): resample record years, pool their storms, rate = pool / years. {method: DataFrame(boot, ARI, value)}."""
    years = np.asarray(sorted(record_years))
    by_year = {y: np.flatnonzero(catalog.table.year.to_numpy() == y) for y in years}
    rows = {m: [] for m in methods}
    for b in range(int(n_boot)):
        ys = rng.choice(years, size=len(years), replace=True)
        pool = np.concatenate([by_year[y] for y in ys])
        if pool.size == 0:
            continue
        res, _ = run_sst(maps, sampler, pool.size / len(years), nsim, 1, rng, methods, pool=pool)
        for m in methods:
            t = levels_table(res[m], levels)
            rows[m] += [{"boot": b, "ARI": r.ARI, "value": r["mean"]} for _, r in t.iterrows()]
    return {m: pd.DataFrame(r) for m, r in rows.items()}
