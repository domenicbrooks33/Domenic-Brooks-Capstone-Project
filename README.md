# SST Capstone Project

Stochastic storm transposition (SST) for watershed precipitation frequency on Oʻahu, following the RainyDay method
(Wright et al., 2017). The computation lives in a small Python package (`src/sstcap`). The notebooks run each step and
**define their own plotting code**, so you can see and change colours, labels and extents where the figure is made.

**First semester research question:** how do **direct** and **isopercental** transposition differ when both resample the island-wide **I**
catalog with uniform placement? References: the **W** catalog resampled at home (control) and the observed watershed PF curve.

## Layout
```
SST Capstone Project/
├─ config/
│  ├─ study.yaml                 # paths and every study setting (one section per methods step)
│  ├─ domains/oahu_all.yaml      # transposition domain (precipitation data only; independent of the normalizer)
│  ├─ normalizers/               # isopercental re-scaling fields: atlas14_5yr_72h.yaml, example_generic_grid.yaml
│  └─ watersheds/                # one selector file per watershed (ala_wai.yaml, waimea.yaml)
├─ src/sstcap/
│  ├─ study.py      # Study: runs and caches each step (start here)
│  ├─ config.py     # config loading, paths, cache keys
│  ├─ data.py       # precipitation windows, grid, DEM, normalizer loading
│  ├─ watershed.py  # fractional mask, footprint, centroid
│  ├─ domain.py     # domain mask, valid positions, normalizer coverage
│  ├─ fftcorr.py    # FFT "valid" cross-correlation (footprint mean at every position at once)
│  ├─ catalog.py    # window scan, I / W scoring, RainyDay storm selection
│  ├─ rescale.py    # direct and isopercental watershed means at every position
│  ├─ sst.py        # samplers, Poisson resampling, return levels, year bootstrap
│  ├─ observed.py   # observed annual maxima, Weibull, GEV (L-moments), bootstrap
│  └─ compare.py    # RQ1 metrics (ratio, log distance, within band)
├─ notebooks/       # 00–05, one per methods step (below)
├─ tests/           # pytest
├─ environment.yml, pyproject.toml
└─ outputs/         # created on first run: cached results and figures (not tracked)
```

## Setup (Windows, Conda)
```
cd "D:\Capstone Project\SST Capstone Project"
conda env create -f environment.yml
conda activate sstcap
python -m pytest -q
jupyter lab
```
Paths in `config/study.yaml` are relative to the project folder and expect the data one level up (`..\data\...`), as in RDSST.
Without `pip install -e .`, the notebooks still find the package through `src/`.

## Notebooks (run in order)
| Notebook | Paper section | What it does |
|---|---|---|
| `00_inputs` | 2.1.2 | Grid, wet-season record, cells with data, DEM, normalizer; study-area, mean-daily-precipitation and normalizer maps |
| `01_watershed_domain` | 2.2.1–2.2.2 | Footprints, valid positions, normalizer coverage, isopercental factor maps |
| `02_storm_catalogs` | 2.2.3 | I and W catalogs, separation check, storm-position and single-storm maps |
| `03_transposition` | 2.2.4 | Grid shift before/after; direct vs isopercental for one storm at every position |
| `04_sst_pf_curves` | 2.2.5, 2.3 | SST, year bootstrap, observed GEV, PF-curve figure |
| `05_rq1_comparison` | 2.3.4 | PF curves for direct vs. isopercental transposition; ratio figure |
| `06_isopercental_diagnostics` | 2.3.5 | Diagnostic metrics to investigate results |

Each notebook starts with the same setup cell, and each map notebook has a **map frame** cell containing every plotting setting
and helper: ChaseSpectral precipitation colours (`cmweather`), Esri shaded relief (`contextily`), degree ticks, dashed grid, Hawaiʻi
inset, and watershed colours (`WS_COLOURS`). Edit them there. Set `BASEMAP = False` (or env `SSTCAP_BASEMAP=0`) to draw offline.
Figures are saved to `outputs/figures/`.

## Using the package
```python
from sstcap.study import Study
study = Study("config/study.yaml")                        # or Study(cfg, overrides={"normalizer": "my_grid"})
inp = study.inputs();  dom, wss = study.domain()
cat = study.catalog("ala_wai", "I")
res = study.sst("ala_wai", "I")                            # {'sortrain', 'levels', 'info'}
curves = study.curves("ala_wai", with_bootstrap=True)      # tidy table: curve, method, ARI, mean, min, max, boot_lo, boot_hi
am, obs = study.observed("ala_wai")
```
Results are cached under `outputs/<domain>__<normalizer>/`, so runs with a different domain or normalizer never overwrite
each other. A cache is reused only if its settings are unchanged. Pass `force=True` to recompute.

## Method conventions
- **Season / duration:** wet season (Oct–Apr) only. A window is 72 h of consecutive retained days, labelled by its last day.
- **Storm separation:** kept storms' **end times are ≥ 144 h apart**, i.e. ≥ 72 h between one 72-h window's end and the next one's start (RainyDay `TIMESEPARATION`).
- **Catalog size:** 250 storms (≈10 per year over 1990–2014). Storm rate λ = storms ÷ years that contain a catalog storm (RainyDay).
- **Position:** stored as the footprint's top-left cell (anchor). Maps draw it at the footprint-centre cell, which is the anchor plus a fixed offset (`Watershed.centre_offset`). Both describe the same placement.
- **Direct:** watershed mean of the transposed storm. **Isopercental:** each cell scaled by \(A_t/A_s\) (normalizer at target over source), then averaged.
- **Zero rule:** a position whose footprint cells are all < 0.5 mm reads 0 (RainyDay).
- **Normalizer coverage:** isopercental needs a positive normalizer value at every domain cell. Missing cells contribute 0, and a warning is printed.

## Adding things
- **A watershed:** add `config/watersheds/<id>.yaml` (exact selector recommended: `field: objectid`, `match: equals`) and list it in `study.yaml`. A selector that matches features outside the precipitation grid (another island) raises an error.
- **A normalizer** (e.g. PRISM or another gridded climatology): copy `normalizers/example_generic_grid.yaml`, then run with `overrides={"normalizer": "<name>"}`.
- **A re-scaling method:** add a function to `rescale.METHODS` and its name to `config.METHODS`.


