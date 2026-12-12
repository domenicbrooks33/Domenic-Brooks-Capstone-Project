"""Step 5, the observed watershed PF: annual maxima of the watershed-mean D-day rain (the W series of the scan),
Weibull plotting positions, GEV by L-moments, and a year-block bootstrap (added; paper 2.3.3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gamma as G


def annual_maxima(scan_df, min_windows=30):
    """Largest D-day watershed mean of each calendar year (wet-season windows). Years with < min_windows windows are dropped."""
    g = scan_df.groupby("year")
    am, n = g.W.max(), g.W.size()
    return am[n >= min_windows]


def weibull_curve(am, aris):
    x = np.sort(np.asarray(am, float))
    n = len(x)
    p = np.arange(1, n + 1) / (n + 1.0)
    aris = np.asarray(aris, float)
    out = np.full(aris.shape, np.nan)
    ok = (aris > 1) & (aris <= n + 1)
    out[ok] = np.interp(1 - 1 / aris[ok], p, x)
    return out


def plotting_positions(am):
    """(ARI, depth) of the ranked annual maxima, largest first: ARI_i = (n + 1) / i."""
    x = np.sort(np.asarray(am, float))[::-1]
    n = len(x)
    return (n + 1) / np.arange(1, n + 1), x


def gev_lmoments(am):
    """GEV by L-moments (Hosking 1990): (xi, alpha, k) with Q(T) = xi + alpha/k (1 - (-ln(1-1/T))^k)."""
    x = np.sort(np.asarray(am, float))
    n = len(x)
    j = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((j - 1) / (n - 1) * x) / n
    b2 = np.sum((j - 1) * (j - 2) / ((n - 1) * (n - 2)) * x) / n
    l1, l2, l3 = b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0
    c = 2 / (3 + l3 / l2) - np.log(2) / np.log(3)
    k = 7.8590 * c + 2.9554 * c ** 2
    alpha = l2 * k / ((1 - 2.0 ** (-k)) * G(1 + k))
    return l1 + alpha * (G(1 + k) - 1) / k, alpha, k


def gev_curve(am, aris):
    xi, alpha, k = gev_lmoments(am)
    y = -np.log(1 - 1 / np.asarray(aris, float))
    return xi + alpha / k * (1 - y ** k)


def observed_table(am, aris):
    return pd.DataFrame({"ARI": np.asarray(aris, float), "empirical": weibull_curve(am, aris), "gev": gev_curve(am, aris)})


def bootstrap(am, aris, n_boot, rng, lo=5, hi=95):
    """Resample whole years with replacement; refit empirical and GEV each time. Returns ARI, emp_lo/hi, gev_lo/hi."""
    x = np.asarray(am, float)
    emp, gev = [], []
    for _ in range(int(n_boot)):
        s = rng.choice(x, size=len(x), replace=True)
        emp.append(weibull_curve(s, aris))
        try:
            gev.append(gev_curve(s, aris))
        except (FloatingPointError, ZeroDivisionError, ValueError):
            continue
    emp, gev = np.array(emp), np.array(gev)
    return pd.DataFrame({"ARI": np.asarray(aris, float), "emp_lo": np.nanpercentile(emp, lo, 0), "emp_hi": np.nanpercentile(emp, hi, 0),
                         "gev_lo": np.nanpercentile(gev, lo, 0), "gev_hi": np.nanpercentile(gev, hi, 0)})
