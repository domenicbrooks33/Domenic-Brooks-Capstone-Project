"""Step 1a, the watershed footprint: polygon -> fractional mask -> trimmed mask (footprint), home anchor, centroid.
RainyDay conventions: fractional mask from an n x n sub-sampling (rastermask 'fraction'); cells without precipitation data get weight 0;
trimmask = the mask cropped to its non-zero bounding box; mnorm = sum(trimmask).
An ANCHOR is the (row, col) of the footprint's top-left corner. The paper names a position by the cell nearest the watershed centroid;
the two labels differ by the fixed offset (cy, cx) below, so the transposition is identical either way."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Grid


def watershed_geometry(shp, selector, crs_override=None, dissolve=True):
    """Shapely geometry (EPSG:4326) of the shapefile features matching the selector {'field', 'values', 'match'}."""
    import geopandas as gpd
    import pandas.api.types as pt
    gdf = gpd.read_file(shp)
    if crs_override:
        gdf = gdf.set_crs(crs_override, allow_override=True)
    if gdf.crs is None:
        raise ValueError(f"{Path(shp).name} has no CRS")
    gdf = gdf.to_crs("EPSG:4326")
    how, field_, values = selector.get("match", "contains"), selector.get("field"), [str(v) for v in selector["values"]]

    def match(s):
        s = s.astype(str).str.strip()
        out = pd.Series(False, index=s.index)
        for v in values:
            out |= (s.str.lower() == v.lower()) if how == "equals" else s.str.contains(v, case=False, regex=False, na=False)
        return out

    if field_:
        if field_ not in gdf.columns:
            raise KeyError(f"field {field_!r} not in the shapefile columns {[c for c in gdf.columns if c != 'geometry']}")
        hit = match(gdf[field_])
    else:
        hit = pd.Series(False, index=gdf.index)
        for c in gdf.columns:
            if c != "geometry" and (pt.is_string_dtype(gdf[c]) or pt.is_object_dtype(gdf[c])):
                hit |= match(gdf[c])
    if not hit.any():
        raise ValueError(f"no watershed matched {selector}")
    sub = gdf.loc[hit]
    if len(sub) > 1 and not dissolve:
        raise ValueError(f"{len(sub)} features matched {selector} and dissolve is false")
    return sub.geometry.union_all() if hasattr(sub.geometry, "union_all") else sub.geometry.unary_union


def fraction_mask(geom, grid: Grid, n_sub=10):
    """Share of every cell inside the polygon (n_sub x n_sub sub-sampling)."""
    import shapely
    ny, nx = grid.shape
    dlat, dlon = grid.dlat, grid.dlon
    minx, miny, maxx, maxy = geom.bounds
    j0 = max(0, int(np.searchsorted(grid.lat, miny - dlat)) - 1)
    j1 = min(ny, int(np.searchsorted(grid.lat, maxy + dlat)) + 1)
    i0 = max(0, int(np.searchsorted(grid.lon, minx - dlon)) - 1)
    i1 = min(nx, int(np.searchsorted(grid.lon, maxx + dlon)) + 1)
    out = np.zeros((ny, nx), dtype=np.float32)
    if j1 <= j0 or i1 <= i0:
        return out
    off = (np.arange(n_sub) + 0.5) / n_sub - 0.5
    lat_s = (grid.lat[j0:j1, None] + off[None, :] * dlat).ravel()
    lon_s = (grid.lon[i0:i1, None] + off[None, :] * dlon).ravel()
    X, Y = np.meshgrid(lon_s, lat_s)
    inside = shapely.contains_xy(geom, X, Y).reshape(j1 - j0, n_sub, i1 - i0, n_sub)
    out[j0:j1, i0:i1] = inside.mean(axis=(1, 3))
    return out


@dataclass
class Watershed:
    id: str
    label: str
    colour: str
    geom: object                 # shapely polygon (EPSG:4326), for maps
    frac: np.ndarray             # (ny, nx) fractional mask on data cells
    y0: int
    x0: int                      # home anchor = top-left corner of the footprint's bounding box
    trimmask: np.ndarray         # (h, w) fractional weights
    area_km2: float              # polygon area (UTM 4N)
    area_retained: float         # share of the polygon's fractional area that sits on data cells
    centroid: tuple              # (lon, lat) of the polygon centroid

    @property
    def h(self):
        return self.trimmask.shape[0]

    @property
    def w(self):
        return self.trimmask.shape[1]

    @property
    def mnorm(self):
        return float(self.trimmask.sum())

    @property
    def footprint(self):
        return self.trimmask > 0

    @property
    def n_cells(self):
        return int(self.footprint.sum())

    @property
    def home(self):
        return (self.y0, self.x0)

    @property
    def centre_offset(self):
        """(cy, cx): footprint-centre cell relative to the anchor. anchor + offset = the cell that represents a position on a map."""
        cy, cx = np.argwhere(self.footprint).mean(axis=0)
        return int(round(cy)), int(round(cx))

    def cells_at(self, anchor, shape):
        """(ny, nx) bool: the footprint placed at an anchor."""
        m = np.zeros(shape, bool)
        a, b = anchor
        m[a:a + self.h, b:b + self.w] = self.footprint
        return m


def build_watershed(ws_id, spec, shp, grid: Grid, has_data, n_sub=10):
    import geopandas as gpd
    geom = watershed_geometry(shp, spec["selector"], spec.get("crs_override"), spec.get("dissolve", True))
    lon0, lat0, lon1, lat1 = geom.bounds
    if lon0 < grid.lon.min() or lon1 > grid.lon.max() or lat0 < grid.lat.min() or lat1 > grid.lat.max():
        raise ValueError(f"watershed {ws_id}: the selector {spec['selector']} matched features outside the precipitation grid "
                         f"(another island?). Use an exact selector, e.g. field: objectid, match: equals")
    raw = fraction_mask(geom, grid, n_sub)
    frac = np.where(has_data, raw, 0.0).astype(np.float32)
    nz = np.argwhere(frac > 0)
    if not len(nz):
        raise ValueError(f"watershed {ws_id}: no cell with data inside the polygon")
    (y0, x0), (y1, x1) = nz.min(0), nz.max(0)
    gs = gpd.GeoSeries([geom], crs="EPSG:4326")
    utm = gs.to_crs("EPSG:32604")
    cen = utm.centroid.to_crs("EPSG:4326").iloc[0]
    return Watershed(ws_id, spec.get("name") or spec.get("label") or ws_id.replace("_", " ").title(), spec.get("colour", "#d62728"), geom, frac, int(y0), int(x0),
                     frac[y0:y1 + 1, x0:x1 + 1].astype(np.float32), float(utm.area.iloc[0] / 1e6),
                     float(frac.sum() / raw.sum()) if raw.sum() else 1.0, (float(cen.x), float(cen.y)))
