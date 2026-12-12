"""Step 0, inputs: the precipitation record (wet-season D-day windows), the grid, the DEM, the normalizer field.
Every gridded input is returned on the PRECIPITATION grid (ascending lat / lon)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

KM_PER_DEG = 111.195


# --------------------------------------------------------------------------------------------- grid
@dataclass
class Grid:
    lat: np.ndarray
    lon: np.ndarray
    dy_km: float
    dx_km: float

    @property
    def shape(self):
        return (len(self.lat), len(self.lon))

    @property
    def dlat(self):
        return float(np.median(np.diff(self.lat)))

    @property
    def dlon(self):
        return float(np.median(np.diff(self.lon)))

    @staticmethod
    def from_coords(lat, lon, rtol=0.02):
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        for name, v in (("lat", lat), ("lon", lon)):
            d = np.diff(v)
            if not np.all(d > 0) or (d.max() - d.min()) > rtol * np.median(d):
                raise ValueError(f"{name} must be strictly increasing and regular")
        return Grid(lat, lon, float(np.median(np.diff(lat))) * KM_PER_DEG,
                    float(np.median(np.diff(lon))) * KM_PER_DEG * float(np.cos(np.deg2rad(lat.mean()))))


# --------------------------------------------------------------------------------------------- precipitation
def open_precip(path, var):
    """Lazy DataArray (time, lat, lon) with ascending lat/lon, plus lat, lon, DatetimeIndex."""
    ds = xr.open_dataset(path)
    names = {}
    for want, cands in (("time", ("time",)), ("lat", ("lat", "latitude", "y")), ("lon", ("lon", "longitude", "x"))):
        names[want] = next((c for c in cands if c in ds[var].dims), None)
        if names[want] is None:
            raise KeyError(f"{var!r} has dims {ds[var].dims}; none of {cands} found")
    da = ds[var].rename({names["time"]: "time", names["lat"]: "lat", names["lon"]: "lon"}).transpose("time", "lat", "lon")
    if da["lat"].values[0] > da["lat"].values[-1]:
        da = da.isel(lat=slice(None, None, -1))
    if da["lon"].values[0] > da["lon"].values[-1]:
        da = da.isel(lon=slice(None, None, -1))
    times = pd.DatetimeIndex(da["time"].values)
    if not (times.is_monotonic_increasing and not times.has_duplicates):
        raise ValueError("time axis must be strictly increasing")
    return da, da["lat"].values.astype(float), da["lon"].values.astype(float), times


def retained_runs(times, months):
    """[(i0, i1), ...] index ranges [i0, i1) of calendar-consecutive retained days."""
    times = pd.DatetimeIndex(times)
    keep = np.isin(times.month, list(months))
    runs, i, n = [], 0, len(times)
    while i < n:
        if not keep[i]:
            i += 1
            continue
        j = i + 1
        while j < n and keep[j] and (times[j] - times[j - 1]) == pd.Timedelta(days=1):
            j += 1
        runs.append((i, j))
        i = j
    return runs


class WindowReader:
    """Full D-day windows of the retained record (all D days retained and consecutive). A window is labelled by its last day;
    Oct-Dec and the following Jan-Apr form one run, so storms are not cut at New Year. Unchanged logic from RDSST."""

    def __init__(self, da, times, months, D):
        self.da, self.times, self.months, self.D = da, pd.DatetimeIndex(times), tuple(months), int(D)
        self.runs = [r for r in retained_runs(self.times, self.months) if r[1] - r[0] >= self.D]
        rows = [(e, e - self.D + 1, k) for k, (i0, i1) in enumerate(self.runs) for e in range(i0 + self.D - 1, i1)]
        t = pd.DataFrame(rows, columns=["end_idx", "start_idx", "run"])
        t["end_date"] = self.times[t.end_idx.values]
        t["end_hours"] = ((t.end_date - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).astype("int64")
        t["year"] = t.end_date.dt.year
        t["month"] = t.end_date.dt.month
        self.table = t.reset_index(drop=True)

    def run_block(self, k):
        """(table rows of run k, window sums (n, ny, nx) float32). NaN / negative values count as 0 (RainyDay nansum)."""
        i0, i1 = self.runs[k]
        blk = np.asarray(self.da.isel(time=slice(i0, i1)).values, dtype=np.float32)
        blk = np.where(np.isfinite(blk) & (blk >= 0), blk, 0.0).astype(np.float32)
        cs = np.zeros((blk.shape[0] + 1,) + blk.shape[1:], dtype=np.float64)
        np.cumsum(blk, axis=0, dtype=np.float64, out=cs[1:])
        return self.table[self.table.run == k], (cs[self.D:] - cs[:-self.D]).astype(np.float32)

    def extract(self, end_idx):
        """Window sums (len(end_idx), ny, nx) for the given end indices (any order)."""
        end_idx = np.asarray(end_idx, dtype=int)
        out = np.zeros((len(end_idx),) + tuple(self.da.shape[1:]), dtype=np.float32)
        runs_of = self.table.set_index("end_idx").loc[end_idx, "run"].to_numpy()
        for k in np.unique(runs_of):
            tab, sums = self.run_block(int(k))
            pos = {e: p for p, e in enumerate(tab.end_idx.to_numpy())}
            for slot in np.flatnonzero(runs_of == k):
                out[slot] = sums[pos[int(end_idx[slot])]]
        return out


def precip_summary(da, times, months, chunk_days=365):
    """One pass over the retained days: share of valid days per cell and mean daily precipitation (mm/day, valid days only)."""
    runs = retained_runs(times, months)
    total = np.zeros(da.shape[1:])
    count = np.zeros(da.shape[1:], dtype=np.int64)
    n_days = 0
    for i0, i1 in runs:
        for j0 in range(i0, i1, chunk_days):
            blk = np.asarray(da.isel(time=slice(j0, min(j0 + chunk_days, i1))).values, dtype=np.float64)
            ok = np.isfinite(blk) & (blk >= 0)
            total += np.where(ok, blk, 0.0).sum(axis=0)
            count += ok.sum(axis=0)
        n_days += i1 - i0
    return count / max(n_days, 1), np.where(count > 0, total / np.maximum(count, 1), np.nan), n_days


# --------------------------------------------------------------------------------------------- other gridded inputs
def _to_grid(da, grid: Grid, d_y, d_x, how="match_or_linear"):
    """2-D DataArray -> values on the precipitation grid. Shared nodes are copied exactly; otherwise bilinear interpolation."""
    da = da.transpose(d_y, d_x)
    ys, xs = np.asarray(da[d_y].values, float), np.asarray(da[d_x].values, float)
    iy = np.array([np.abs(ys - v).argmin() for v in grid.lat])
    ix = np.array([np.abs(xs - v).argmin() for v in grid.lon])
    tol = 0.01 * min(np.median(np.abs(np.diff(ys))), np.median(np.abs(np.diff(xs))))
    if how == "match_or_linear" and np.abs(ys[iy] - grid.lat).max() <= tol and np.abs(xs[ix] - grid.lon).max() <= tol:
        return da.values[np.ix_(iy, ix)].astype(float), "matched"
    return da.sortby(d_y).sortby(d_x).interp({d_y: grid.lat, d_x: grid.lon}, method="linear").values.astype(float), "interpolated"


def _dims(da):
    low = {str(d).lower(): d for d in da.dims}
    pick = lambda *c: next((low[x] for x in c if x in low), None)  # noqa: E731
    return pick, pick("y", "lat", "latitude"), pick("x", "lon", "longitude")


def read_raster(path):
    """GeoTIFF (lon/lat) or 2-D NetCDF -> DataArray (lat, lon)."""
    p = Path(path)
    if p.suffix.lower() in (".tif", ".tiff"):
        import rasterio
        with rasterio.open(p) as src:
            if src.crs is not None and not src.crs.is_geographic:
                raise ValueError(f"{p.name} is in a projected CRS ({src.crs}); reproject it to EPSG:4326 first")
            a = src.read(1).astype(float)
            t = src.transform
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
            xs = t.c + (np.arange(src.width) + 0.5) * t.a
            ys = t.f + (np.arange(src.height) + 0.5) * t.e
        return xr.DataArray(a, dims=("lat", "lon"), coords={"lat": ys, "lon": xs}).sortby("lat").sortby("lon")
    ds = xr.open_dataset(p)
    v = next(iter(ds.data_vars))
    return ds[v]


def load_dem(path, grid: Grid):
    """DEM (m) on the precipitation grid; None if there is no DEM file."""
    if path is None or not Path(path).exists():
        return None
    da = read_raster(path)
    _, d_y, d_x = _dims(da)
    return _to_grid(da, grid, d_y, d_x, how="linear")[0].astype(np.float32)


def load_normalizer(spec: dict, path, grid: Grid):
    """The re-scaling field (mm) on the precipitation grid, NaN where the file has no value. Returns (field, info).
    kind 'atlas14': picks one ARI / duration / confidence / region from the Atlas 14 NetCDF.
    kind 'grid'   : any 2-D NetCDF variable or GeoTIFF."""
    kind = spec["kind"]
    if kind == "atlas14":
        ds = xr.open_dataset(path)
        var = spec.get("var") or next((v for v in ("precip", "pr", "depth") if v in ds.data_vars), max(ds.data_vars, key=lambda v: ds[v].ndim))
        da = ds[var]
        pick, d_y, d_x = _dims(da)
        d_ari, d_dur, d_conf, d_reg = pick("ari", "return_period"), pick("duration", "dur"), pick("confidence", "conf"), pick("reg", "region")
        vals = np.asarray(da[d_ari].values, float)
        k = np.flatnonzero(np.isclose(vals, float(spec["ari"])))
        if not len(k):
            raise ValueError(f"ARI {spec['ari']} not in the Atlas file (has {vals.tolist()})")
        da = da.isel({d_ari: int(k[0])}, drop=True)
        dur = np.asarray(da[d_dur].values)
        days = dur.astype("timedelta64[s]").astype(float) / 86400.0 if np.issubdtype(dur.dtype, np.timedelta64) else dur.astype(float) / 24.0
        k = np.flatnonzero(np.isclose(days, float(spec["duration_days"])))
        if not len(k):
            raise ValueError(f"{spec['duration_days']}-day duration not in the Atlas file (has {days.tolist()} days)")
        da = da.isel({d_dur: int(k[0])}, drop=True)
        if d_conf is not None:
            labels = [str(x) for x in da[d_conf].values]
            da = da.isel({d_conf: labels.index(str(spec.get("confidence", "mean")))}, drop=True)
        if d_reg is not None:
            labels = [str(x) for x in da[d_reg].values]
            r = spec.get("region")
            da = da.isel({d_reg: labels.index(str(r)) if r is not None and str(r) in labels else 0}, drop=True)
    elif kind == "grid":
        da = xr.open_dataset(path)[spec["var"]] if spec.get("var") else read_raster(path)
    else:
        raise ValueError(f"unknown normalizer kind {kind!r}")
    _, d_y, d_x = _dims(da)
    out, how = _to_grid(da, grid, d_y, d_x)
    out = out * float(spec.get("scale_to_mm", 1.0))
    out[~(np.isfinite(out) & (out > 0))] = np.nan
    return out.astype(np.float32), {"regridding": how}
