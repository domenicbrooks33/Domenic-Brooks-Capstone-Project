"""Step 1b, the transposition domain and the valid source positions (anchors).
domain       = cells with precipitation data (precip.valid_frac), optionally cut by a polygon. It does NOT depend on the normalizer.
valid anchor = every footprint cell lies inside the domain (RainyDay lines 993-995), optionally limited by elevation (next semester's RQ).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .fftcorr import ValidCorrelator


def anchors_inside(domain, footprint):
    fp = np.asarray(footprint, float)
    c = ValidCorrelator(np.asarray(domain).shape, fp)(np.asarray(domain, float))
    return np.rint(c) >= fp.sum() - 1e-6


def anchor_mean(field2d, trimmask, require_all_finite=True):
    """Mask-weighted mean of a field with the footprint at every anchor (NaN where any footprint cell is NaN)."""
    f = np.asarray(field2d, float)
    fin = np.isfinite(f)
    s = ValidCorrelator(f.shape, trimmask)(np.where(fin, f, 0.0)) / trimmask.sum()
    if require_all_finite:
        n_fin = np.rint(ValidCorrelator(f.shape, (trimmask > 0).astype(float))(fin.astype(float)))
        s = np.where(n_fin >= (trimmask > 0).sum(), s, np.nan)
    return s


def polygon_mask(path, grid):
    import geopandas as gpd
    import shapely
    g = gpd.read_file(path).to_crs("EPSG:4326").geometry.union_all()
    X, Y = np.meshgrid(grid.lon, grid.lat)
    return shapely.contains_xy(g, X, Y)


@dataclass
class Domain:
    name: str
    mask: np.ndarray                       # (ny, nx) bool
    valid: dict = field(default_factory=dict)        # ws_id -> (Ay, Ax) bool valid anchors
    elev_dz: dict = field(default_factory=dict)      # ws_id -> |footprint-mean elevation - home| at every anchor (if a limit is set)

    def table(self, watersheds):
        rows = []
        for w, ws in watersheds.items():
            v = self.valid[w]
            rows.append({"watershed": w, "footprint_cells": ws.n_cells, "area_km2": round(ws.area_km2, 1),
                         "mask_area_retained": round(ws.area_retained, 4), "valid_positions": int(v.sum()),
                         "share_of_anchor_grid": round(float(v.mean()), 3)})
        return pd.DataFrame(rows)


def build_domain(name, spec, has_data, grid, watersheds, dem=None, polygon=None):
    mask = np.asarray(has_data, bool).copy()
    if polygon is not None:
        mask &= polygon_mask(polygon, grid)
    d = Domain(name, mask)
    lim = spec.get("elev_limit_m")
    if lim is not None and dem is None:
        raise ValueError("domain.elev_limit_m needs a DEM (paths.dem)")
    for w, ws in watersheds.items():
        v = anchors_inside(mask, ws.footprint)
        if lim is not None:
            zb = anchor_mean(dem, ws.trimmask)
            dz = np.abs(zb - zb[ws.y0, ws.x0])
            d.elev_dz[w] = dz
            v &= np.isfinite(dz) & (dz <= float(lim))
        if not v[ws.y0, ws.x0]:
            raise ValueError(f"watershed {w}: its own position is not a valid anchor (footprint not inside the domain)")
        d.valid[w] = v
    return d


def normalizer_coverage(norm, domain: Domain):
    """Cells of the domain without a finite, positive normalizer value. Isopercental re-scaling needs a value at every domain cell."""
    bad = domain.mask & ~np.isfinite(norm)
    return {"domain_cells": int(domain.mask.sum()), "cells_without_value": int(bad.sum()), "share_covered": 1 - bad.sum() / max(domain.mask.sum(), 1)}, bad
