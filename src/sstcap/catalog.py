"""Step 2, storm catalogs (RainyDay_Py3.py 1055-1106, RainyDay_functions.catalogFFT_irregular).
For every full D-day window, the window sum is cross-correlated with the footprint (FFT) and divided by mnorm: the watershed-mean
rain at every anchor in one operation. Each catalog KIND turns that map into one score per window:
    I  the best VALID anchor anywhere in the domain       (RainyDay's catalog)
    W  the value at the watershed's own anchor            (the watershed's own storms; the W-home control)
RainyDay's online selection rule then keeps n_storms windows whose END times are >= time_separation_h apart.
New catalog kinds (e.g. next semester's N) are added in SCORERS without touching the rest."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from .fftcorr import ValidCorrelator

I64MIN = np.iinfo(np.int64).min // 4


def rainyday_select(values, end_hours, n_storms, sep_hours, forbidden=None):
    """Literal port of RainyDay's online catalog rule. Returns (indices into the series, values), strongest first."""
    values = np.asarray(values, float)
    end_hours = np.asarray(end_hours, dtype=np.int64)
    catmax = np.zeros(int(n_storms))
    cattime = np.full(int(n_storms), I64MIN, dtype=np.int64)
    catwin = np.full(int(n_storms), -1, dtype=np.int64)
    for k in range(len(values)):
        v = values[k]
        if not np.isfinite(v) or (forbidden is not None and forbidden[k]):
            continue
        minind = int(np.argmin(catmax))
        if v > catmax[minind]:
            close = (end_hours[k] - cattime) < sep_hours
            if close.any():
                ci = np.flatnonzero(close)
                if len(ci) > 1:
                    raise RuntimeError("two kept storms are within the separation of one window; the series is not time-ordered")
                c = int(ci[0])
                if v >= catmax[c]:
                    catmax[c], cattime[c], catwin[c] = v, end_hours[k], k
            else:
                catmax[minind], cattime[minind], catwin[minind] = v, end_hours[k], k
    keep = catwin >= 0
    order = np.argsort(-catmax[keep], kind="stable")
    return catwin[keep][order], catmax[keep][order]


def _best(c, allowed):
    """Per window: max of c over the allowed anchors, with its (row, col). c: (b, Ay, Ax)."""
    b, Ay, Ax = c.shape
    res = np.where(allowed[None], c, -np.inf).reshape(b, -1)
    idx = res.argmax(axis=1)
    return res[np.arange(b), idx], idx // Ax, idx % Ax


def score_I(c, ws, valid):
    v, y, x = _best(c, valid)
    return v, y, x


def score_W(c, ws, valid):
    n = c.shape[0]
    return c[:, ws.y0, ws.x0], np.full(n, ws.y0), np.full(n, ws.x0)


SCORERS = {"I": score_I, "W": score_W}


def scan(reader, ws, valid, kinds, log=print):
    """Score every window of the record. Returns a DataFrame: end_idx, end_date, end_hours, year, month, and per kind K: K, Ky, Kx."""
    corr = ValidCorrelator(reader.da.shape[1:], ws.trimmask)
    parts = []
    for k in range(len(reader.runs)):
        tab, sums = reader.run_block(k)
        c = corr(sums) / ws.mnorm
        df = tab[["end_idx", "end_date", "end_hours", "year", "month"]].reset_index(drop=True).copy()
        for kind in kinds:
            v, y, x = SCORERS[kind](c, ws, valid)
            df[kind], df[kind + "y"], df[kind + "x"] = v, y.astype(int), x.astype(int)
        parts.append(df)
        if (k + 1) % 5 == 0 or k == len(reader.runs) - 1:
            log(f"   {ws.id}: scanned season {k + 1}/{len(reader.runs)}")
    if not parts:
        raise ValueError("no complete wet-season windows in the record (check precip.months and catalog.duration_days)")
    return pd.concat(parts, ignore_index=True)


@dataclass
class Catalog:
    ws_id: str
    kind: str
    table: pd.DataFrame          # rank, scan_row, end_idx, end_date, end_hours, year, month, value, ay, ax
    fields: np.ndarray           # (n, ny, nx) float32: D-day totals of every storm (the whole grid)

    @property
    def n(self):
        return len(self.table)

    def save(self, path, grid):
        t = self.table
        cols = ("rank", "scan_row", "end_idx", "end_hours", "value", "ay", "ax")
        xr.Dataset({"fields": (("storm", "lat", "lon"), self.fields.astype(np.float32)), **{c: (("storm",), t[c].to_numpy()) for c in cols}},
                   coords={"storm": np.arange(self.n), "lat": grid.lat, "lon": grid.lon},
                   attrs={"ws_id": self.ws_id, "kind": self.kind}).to_netcdf(path, encoding={"fields": {"zlib": True, "complevel": 3}})

    @staticmethod
    def load(path):
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        t = pd.DataFrame({c: ds[c].values for c in ("rank", "scan_row", "end_idx", "end_hours", "value", "ay", "ax")})
        t["end_date"] = pd.Timestamp("1970-01-01") + pd.to_timedelta(t.end_hours, unit="h")
        t["year"], t["month"] = t.end_date.dt.year, t.end_date.dt.month
        return Catalog(ds.attrs["ws_id"], ds.attrs["kind"], t, ds["fields"].values.astype(np.float32))


def select(scan_df, kind, n_storms, sep_hours):
    idx, vals = rainyday_select(scan_df[kind].to_numpy(), scan_df.end_hours.to_numpy(), n_storms, sep_hours)
    t = scan_df.iloc[idx][["end_idx", "end_date", "end_hours", "year", "month"]].reset_index(drop=True).copy()
    t.insert(0, "scan_row", np.asarray(idx, dtype=np.int64))
    t.insert(0, "rank", np.arange(1, len(idx) + 1))
    t["value"] = np.asarray(vals, float)
    t["ay"] = scan_df.iloc[idx][kind + "y"].to_numpy().astype(int)
    t["ax"] = scan_df.iloc[idx][kind + "x"].to_numpy().astype(int)
    return t
