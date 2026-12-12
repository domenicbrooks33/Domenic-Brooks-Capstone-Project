"""Study: runs and caches each step, one method per step, so every notebook calls exactly the step it shows.

    study = Study("config/study.yaml")
    inp  = study.inputs()                    # step 0: grid, has_data, mean daily precip, DEM, normalizer (+ coverage check)
    dom  = study.domain()                    # step 1: watersheds (footprints) and valid source positions
    cat  = study.catalog("ala_wai", "I")     # step 2: storm catalog (scan is cached and shared by all kinds)
    mp   = study.maps("ala_wai", "I")        # step 3: watershed mean of every storm at every position, per method
    res  = study.sst("ala_wai", "I")         # step 4: SST annual maxima and return levels (uniform; W -> 'home')
    obs  = study.observed("ala_wai")         # step 5: observed annual maxima, Weibull, GEV, bootstrap
Switch the domain or the normalizer with overrides, e.g. Study(cfg, overrides={"normalizer": "prism_map"}); results are cached per
<domain>__<normalizer> so runs never overwrite each other."""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import catalog as C
from . import data as D
from . import domain as DM
from . import observed as OB
from . import rescale as R
from . import sst as S
from . import watershed as W
from .config import config_hash, load_config, out_dir, resolve, run_name


@dataclass
class Inputs:
    grid: D.Grid
    has_data: np.ndarray        # (ny, nx) bool: valid on >= precip.valid_frac of the retained days
    valid_frac: np.ndarray
    mean_daily: np.ndarray      # mm/day over the retained days
    n_days: int
    years: tuple                # (first, last) calendar year of the record
    dem: np.ndarray | None
    norm: np.ndarray            # normalizer (mm) on the grid, NaN where missing
    norm_info: dict


class Study:
    def __init__(self, config_path, overrides=None, root=None, log=print):
        self.cfg = load_config(config_path, overrides, root)
        self.log = log
        self._inputs = self._dom = self._ws = self._reader = None
        self._scans, self._cats, self._maps = {}, {}, {}

    # ------------------------------------------------------------------ helpers
    @property
    def watersheds(self):
        return list(self.cfg["watersheds"])

    @property
    def run(self):
        return run_name(self.cfg)

    def _rng(self, *tag):
        return np.random.default_rng(np.random.SeedSequence([int(self.cfg["sst"]["seed"]), zlib.crc32("|".join(map(str, tag)).encode())]))

    def reader(self):
        if self._reader is None:
            da, lat, lon, times = D.open_precip(resolve(self.cfg, "precip"), self.cfg["precip"]["var"])
            self._reader = D.WindowReader(da, times, self.cfg["precip"]["months"], self.cfg["catalog"]["duration_days"])
        return self._reader

    # ------------------------------------------------------------------ step 0: inputs
    def inputs(self, force=False):
        if self._inputs is not None and not force:
            return self._inputs
        p = self.cfg["precip"]
        f = out_dir(self.cfg, "_inputs") / "precip_summary.npz"
        key = config_hash(self.cfg, ["precip"]) + str(resolve(self.cfg, "precip"))
        da, lat, lon, times = D.open_precip(resolve(self.cfg, "precip"), p["var"])
        grid = D.Grid.from_coords(lat, lon)
        if f.exists() and not force and str(np.load(f)["key"]) == key:
            z = np.load(f)
            vf, md, nd = z["valid_frac"], z["mean_daily"], int(z["n_days"])
            self.log("inputs: precipitation summary from cache")
        else:
            self.log("inputs: reading the precipitation record once (valid days, mean daily precipitation) ...")
            vf, md, nd = D.precip_summary(da, times, p["months"])
            np.savez(f, key=key, valid_frac=vf, mean_daily=md, n_days=nd)
        has = vf >= float(p["valid_frac"])
        ns = self.cfg["normalizer_spec"]
        norm, info = D.load_normalizer(ns, resolve(self.cfg, ns["path"]), grid)
        self._inputs = Inputs(grid, has, vf, np.where(has, md, np.nan), nd, (int(times[0].year), int(times[-1].year)),
                              D.load_dem(resolve(self.cfg, "dem"), grid), norm, info)
        return self._inputs

    # ------------------------------------------------------------------ step 1: watersheds and domain
    def watershed(self, ws_id):
        return self.domain()[1][ws_id]

    def domain(self):
        if self._dom is None:
            inp = self.inputs()
            shp = resolve(self.cfg, "watersheds")
            n = int(self.cfg["catalog"]["n_sub"])
            self._ws = {w: W.build_watershed(w, self.cfg["ws_specs"][w], shp, inp.grid, inp.has_data, n) for w in self.watersheds}
            ds = self.cfg["domain_spec"]
            self._dom = DM.build_domain(self.cfg["domain"], ds, inp.has_data, inp.grid, self._ws, inp.dem, resolve(self.cfg, ds.get("polygon")))
            cov, _ = DM.normalizer_coverage(inp.norm, self._dom)
            if cov["cells_without_value"] and "iso" in self.cfg["sst"]["methods"]:
                self.log(f"WARNING: the normalizer has no value at {cov['cells_without_value']:,} of {cov['domain_cells']:,} domain cells; "
                         "rain there contributes 0 to isopercental sums (see notebook 00)")
        return self._dom, self._ws

    # ------------------------------------------------------------------ step 2: catalogs
    def scan(self, ws_id, force=False):
        if ws_id in self._scans and not force:
            return self._scans[ws_id]
        dom, wss = self.domain()
        d = out_dir(self.cfg, self.run)
        f = d / f"scan_{ws_id}.csv"
        meta_f = d / f"scan_{ws_id}.json"
        meta = {"h": config_hash(self.cfg, ["precip", "catalog", "domain_spec", "ws_specs"]), "valid": int(dom.valid[ws_id].sum())}
        if f.exists() and not force and meta_f.exists() and json.loads(meta_f.read_text()) == meta:
            sc = pd.read_csv(f, parse_dates=["end_date"])
        else:
            self.log(f"catalogs: scanning every {self.cfg['catalog']['duration_days']}-day window for {ws_id} ...")
            sc = C.scan(self.reader(), wss[ws_id], dom.valid[ws_id], self.cfg["catalog"]["kinds"], self.log)
            sc.to_csv(f, index=False)
            meta_f.write_text(json.dumps(meta))
        self._scans[ws_id] = sc
        return sc

    def catalog(self, ws_id, kind, force=False):
        k = (ws_id, kind)
        if k in self._cats and not force:
            return self._cats[k]
        c = self.cfg["catalog"]
        d = out_dir(self.cfg, self.run)
        f = d / f"catalog_{ws_id}_{kind}.nc"
        sc = self.scan(ws_id)
        tab = C.select(sc, kind, int(c["n_storms"]), float(c["time_separation_h"]))
        if f.exists() and not force:
            cat = C.Catalog.load(f)
            if cat.n == len(tab) and np.array_equal(cat.table.end_idx.to_numpy(), tab.end_idx.to_numpy()):
                self._cats[k] = cat
                return cat
        fields = self.reader().extract(tab.end_idx.to_numpy())
        cat = C.Catalog(ws_id, kind, tab, fields)
        cat.save(f, self.inputs().grid)
        self._cats[k] = cat
        return cat

    def record_years(self, ws_id):
        return sorted(self.scan(ws_id).year.unique())

    # ------------------------------------------------------------------ step 3: transposition / re-scaling maps
    def maps(self, ws_id, kind):
        k = (ws_id, kind)
        if k not in self._maps:
            self._maps[k] = R.compute_maps(self.catalog(ws_id, kind).fields, self.watershed(ws_id), self.inputs().norm,
                                           tuple(self.cfg["sst"]["methods"]), self.cfg["sst"]["zero_if_all_below_mm"])
        return self._maps[k]

    def sampler(self, ws_id, placement):
        dom, wss = self.domain()
        return S.Sampler(placement, dom.valid[ws_id], wss[ws_id].home)

    @staticmethod
    def placement_for(kind):
        return "home" if kind == "W" else "uniform"

    # ------------------------------------------------------------------ step 4: SST
    def sst(self, ws_id, kind, placement=None, force=False):
        """{'sortrain': {method: (n_years, n_real)}, 'levels': {method: DataFrame}, 'info': dict}."""
        placement = placement or self.placement_for(kind)
        cat = self.catalog(ws_id, kind)
        s = self.cfg["sst"]
        methods = tuple(s["methods"]) if placement != "home" else ("direct",)
        f = out_dir(self.cfg, self.run) / f"sst_{ws_id}_{kind}_{placement}.npz"
        meta = {"h": config_hash(self.cfg, ["sst", "catalog", "precip", "domain_spec", "normalizer_spec", "ws_specs"]), "n": int(cat.n),
                "v0": float(cat.table.value.iloc[0])}
        if f.exists() and not force:
            z = np.load(f, allow_pickle=False)
            if json.loads(str(z["meta"])) == meta:
                return self._unpack(z)
        n_years = S.rate_years(cat, self.record_years(ws_id), s["n_years_rule"])
        res, info = S.run_sst(self.maps(ws_id, kind), self.sampler(ws_id, placement), cat.n / n_years, int(s["n_years"]),
                              int(s["n_realizations"]), self._rng(ws_id, kind, placement), methods)
        info.update({"n_storms": int(cat.n), "n_years_for_rate": n_years, "placement": placement})
        np.savez_compressed(f, meta=json.dumps(meta), info=json.dumps(info), **{f"sort_{m}": v for m, v in res.items()})
        return self._unpack(np.load(f, allow_pickle=False))

    def _unpack(self, z):
        sort = {k[5:]: z[k] for k in z.files if k.startswith("sort_")}
        return {"sortrain": sort, "levels": {m: S.levels_table(v, self.cfg["sst"]["return_levels"]) for m, v in sort.items()},
                "info": json.loads(str(z["info"]))}

    def bootstrap(self, ws_id, kind, placement=None, force=False):
        placement = placement or self.placement_for(kind)
        methods = tuple(self.cfg["sst"]["methods"]) if placement != "home" else ("direct",)
        f = out_dir(self.cfg, self.run) / f"boot_{ws_id}_{kind}_{placement}.pkl"
        meta = config_hash(self.cfg, ["sst", "bootstrap", "catalog", "precip", "domain_spec", "normalizer_spec", "ws_specs"])
        if f.exists() and not force:
            blob = pd.read_pickle(f)
            if blob["meta"] == meta:
                return blob["boot"]
        b = self.cfg["bootstrap"]
        boot = S.bootstrap_years(self.maps(ws_id, kind), self.sampler(ws_id, placement), self.catalog(ws_id, kind), self.record_years(ws_id),
                                 b["n"], b["n_years"], b["levels"], self._rng(ws_id, kind, placement, "boot"), methods)
        pd.to_pickle({"meta": meta, "boot": boot}, f)
        return boot

    # ------------------------------------------------------------------ step 5: observed
    def observed(self, ws_id, with_bootstrap=True):
        o = self.cfg["observed"]
        am = OB.annual_maxima(self.scan(ws_id), int(o["min_windows"]))
        tab = OB.observed_table(am, o["levels"])
        if with_bootstrap:
            tab = tab.merge(OB.bootstrap(am, o["levels"], o["bootstrap_n"], self._rng(ws_id, "observed")), on="ARI")
        return am, tab

    # ------------------------------------------------------------------ tidy curves for step 6
    def curves(self, ws_id, with_bootstrap=False):
        """Tidy table: ws, curve (I / W-home), method, ARI, mean, min, max (+ boot_lo / boot_hi)."""
        rows = []
        for kind in self.cfg["catalog"]["kinds"]:
            r = self.sst(ws_id, kind)
            boot = self.bootstrap(ws_id, kind) if with_bootstrap else None
            label = f"{kind}-home" if self.placement_for(kind) == "home" else kind
            for m, lv in r["levels"].items():
                for _, x in lv.iterrows():
                    row = {"ws": ws_id, "curve": label, "method": m, "ARI": x.ARI, "mean": x["mean"], "min": x["min"], "max": x["max"]}
                    if boot is not None and len(boot.get(m, [])):
                        v = boot[m][boot[m].ARI == x.ARI].value
                        if len(v):
                            row["boot_lo"], row["boot_hi"] = float(np.percentile(v, 5)), float(np.percentile(v, 95))
                    rows.append(row)
        return pd.DataFrame(rows)
