# SST Capstone Project

Hello! This is repo for my Capstone project as part of the UIUC Weather and Climate Risk Analaysis Master's Program. The study investigates stochastic storm transposition (SST)
and its use in watershed precipitation frequnecy analysis in complex terrain, specifially looking at how climatological (or "isopercental") rescaling of storm
transpositions changes the SST-dervied PF. For this study, I adapt the SST framework established by the **RainyDay** Python package (Wright et al. 2017).

**Main Goal:** To examine the sensitivities of different rescaling methods and transposition domain definitions on output watershed PF using SST in Hawaii, where no previous PF studies using SST have been conducted.

**First Semester Research Question:** How does isopercental rescaling change the SST-derived watershed PF curve relative to direct transposition, and how does each compare with the watershed's observed annual maxima? 

Study setup: Ala Wai and Waimea watersheds on Oahu, Hawaii, Longman daily rainfall (1990-2014, Oct-Apr only), 72-h storms, NOAA Atlas 14 5-yr 72-h depths as basis for rescaling.

## Layout

```
SST Capstone Project/
  config/
    study.yaml             paths and all study settings
    domains/oahu_all.yaml  transposition domain
    normalizers/           rescaling fields (atlas14_5yr_72h.yaml, example_generic_grid.yaml)
    watersheds/            one selector file per watershed (ala_wai.yaml, waimea.yaml)
  src/sstcap/
    study.py      runs and caches each step (start here)
    config.py     config loading, paths, cache keys
    data.py       precipitation windows, grid, DEM, normalizer
    watershed.py  fractional mask, footprint, centroid
    domain.py     domain mask, valid positions, normalizer coverage
    fftcorr.py    FFT cross-correlation (footprint mean at every position)
    catalog.py    window scan, I and W catalogs, RainyDay storm selection
    rescale.py    direct and isopercental watershed means
    sst.py        Poisson resampling, return levels, year bootstrap
    observed.py   observed annual maxima, Weibull, GEV (L-moments), bootstrap
    compare.py    isopercental effect and reference ratios
  notebooks/      00-06, run in order
  tests/          pytest
  outputs/        created on first run (cached results and figures, not tracked)
  environment.yml, pyproject.toml
```

## Setup (Conda)

```
conda env create -f environment.yml
conda activate sstcap
```

Paths in `config/study.yaml` are relative to the project folder and expect the data one level up (`..\data\...`)

## Notebooks

| Notebook | Purpose |
|---|---|
| 00_inputs | Grid, wet-season record, DEM, normalizer. Study area, mean daily precipitation, and Atlas 14 maps |
| 01_watershed_domain | Footprints and valid positions |
| 02_storm_catalogs | I and W catalogs, storm separation check, storm maps |
| 03_transposition | Direct and isopercental transposition example for one storm |
| 04_sst_pf_curves  | SST runs, year bootstrap, observed GEV |
| 05_rq1_comparison | PF curves, isopercental effect, reference ratios |
| 06_isopercental_diagnostics | Relative wetness, isopercental factor, annual-maximum draws, below-2-year fraction |

Each notebook roughly corresponds to each step in the methodology. Figures are saved to `outputs/figures/`.

## Using the package

```python
from sstcap.study import Study
study = Study("config/study.yaml")
inp = study.inputs()
dom, wss = study.domain()
cat = study.catalog("ala_wai", "I")
res = study.sst("ala_wai", "I")
curves = study.curves("ala_wai", with_bootstrap=True)
am, obs = study.observed("ala_wai")
```

Results are cached under `outputs/<domain>__<normalizer>/`, so runs with a different domain or normalizer don't overwrite each other. A cache is only reused if its settings haven't changed. Pass `force=True` to recompute.

## Method notes

- Season and duration: Oct-Apr only. A window is 72 h of consecutive retained days, labeled by its last day.
- Storm separation: kept storms end at least 144 h apart (RainyDay TIMESEPARATION convention).
- Catalog size: 250 storms, about 10 per year. Storm rate = storms / years containing a catalog storm.
- Position: stored as the footprint's top-left cell. Maps plot it at the footprint center cell (fixed offset). Both describe the same placement.
- Direct: footprint mean of the transposed storm, no rescaling.
- Isopercental: each cell is rescaled as P_t = (P_s / A_s) * A_t, then averaged over the footprint.
- Pairing: direct and isopercental use the same random draws (same storms, counts, and positions).
- Zero rule: a position whose footprint cells are all below 0.5 mm reads 0 (RainyDay convention).
- Normalizer coverage: isopercental needs a positive normalizer value at every domain cell. Missing cells contribute 0 and a warning is printed.

## Adding things

- Watershed: add `config/watersheds/<id>.yaml` (exact selector recommended: `field: objectid`, `match: equals`) and list it in `study.yaml`.
- Normalizer (e.g. PRISM or another climatology grid): copy `normalizers/example_generic_grid.yaml`, then run with `overrides={"normalizer": "<name>"}`.
- Rescaling method: add a function to `rescale.METHODS` and its name to `config.METHODS`.

## References
Wright, D. B., R. Mantilla, and C. D. Peters-Lidard, 2017: A remote sensing-based tool for assessing rainfall-driven hazards. Environ. Modell. Software, 90, 34–54, https://doi.org/10.1016/j.envsoft.2016.12.006.
