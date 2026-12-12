import numpy as np
from scipy.signal import correlate
from sstcap.fftcorr import valid_correlate
from sstcap.catalog import rainyday_select

def test_fft_matches_direct():
    r = np.random.default_rng(1); f = r.random((40, 50)); k = r.random((6, 7))
    assert np.allclose(valid_correlate(f, k), correlate(f, k, mode="valid"), atol=1e-8)

def test_separation_144h():
    vals = np.array([10, 9, 8, 7.]); ends = np.array([0, 72, 144, 300.])
    keep, _ = rainyday_select(vals, ends, 4, 144)
    e = np.sort(ends[keep]); assert np.all(np.diff(e) >= 144)
