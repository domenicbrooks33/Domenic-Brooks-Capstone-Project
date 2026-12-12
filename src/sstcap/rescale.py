"""Step 3, transposition and re-scaling (RainyDay SSTalt / SSTalt_normalized).
For a storm S read with the footprint at anchor (y, x):
    direct       = sum(S[y:y+h, x:x+w] * trimmask) / mnorm
    isopercental = sum(S[win] * A_home / A[win] * trimmask) / mnorm      (cell by cell: P_t = P_s * A_t / A_s)
Both are linear in S, so one FFT correlation per storm gives the value at EVERY anchor:
    direct = corr(S, trimmask) / mnorm          iso = corr(S / A, trimmask * A_home) / mnorm
A draw in the SST is then a table look-up. A window whose cells are all < 0.5 mm reads 0 (RainyDay).
A new re-scaling method = a new entry in METHODS returning (field multiplier, kernel)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv

from .fftcorr import ValidCorrelator


def _direct(ws, norm):
    return None, ws.trimmask


def _iso(ws, norm):
    if norm is None:
        raise ValueError("isopercental re-scaling needs a normalizer field")
    a = np.asarray(norm, float)
    inv = np.where(np.isfinite(a) & (a > 0), 1.0 / np.where(a > 0, a, 1.0), 0.0)
    home = np.nan_to_num(a[ws.y0:ws.y0 + ws.h, ws.x0:ws.x0 + ws.w], nan=0.0)
    return inv, ws.trimmask * home


METHODS = {"direct": _direct, "iso": _iso}


@dataclass
class StormMaps:
    maps: dict                    # method -> (n_storms, Ay*Ax) float32
    shape: tuple                  # (Ay, Ax)

    def get(self, method):
        return self.maps[method]

    def as2d(self, method, i):
        return self.maps[method][i].reshape(self.shape)


def window_max(S, h, w):
    a = swv(S, w, axis=2).max(axis=-1)
    return swv(a, h, axis=1).max(axis=-1)


def compute_maps(fields, ws, norm, methods=("direct", "iso"), zero_thr=0.5, block=16):
    n, ny, nx = fields.shape
    Ay, Ax = ny - ws.h + 1, nx - ws.w + 1
    setup = {m: METHODS[m](ws, norm) for m in methods}
    corr = {m: ValidCorrelator((ny, nx), k) for m, (_, k) in setup.items()}
    out = {m: np.empty((n, Ay * Ax), dtype=np.float32) for m in methods}
    for a in range(0, n, block):
        S = fields[a:a + block].astype(np.float64)
        z = window_max(S, ws.h, ws.w) < float(zero_thr) if zero_thr else None
        for m, (mult, _) in setup.items():
            v = corr[m](S if mult is None else S * mult) / ws.mnorm
            if z is not None:
                v[z] = 0.0
            out[m][a:a + block] = v.reshape(len(S), -1)
    return StormMaps(out, (Ay, Ax))


def factor_map(ws, norm):
    """Isopercental factor for spatially uniform rain at every anchor: mask-weighted mean of A_home / A_source (> 1 = scaled up)."""
    inv, k = _iso(ws, norm)
    return ValidCorrelator(np.asarray(norm).shape, k)(inv) / ws.mnorm
