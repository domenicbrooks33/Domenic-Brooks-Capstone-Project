"""Cross-correlation by FFT, restricted to positions where the kernel lies fully inside the field (unchanged from RDSST).
RainyDay calls scipy.signal.correlate(field, kernel, mode='valid') (RainyDay_functions.catalogFFT_irregular).
    result[..., a, b] = sum_{i,j} field[..., a+i, b+j] * kernel[i, j]       (a, b = the kernel's top-left 'anchor')
Valid anchors never wrap around, so padding the field to the next fast FFT length is exact.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft


class ValidCorrelator:
    def __init__(self, shape, kernel):
        ny, nx = int(shape[0]), int(shape[1])
        kernel = np.asarray(kernel, dtype=np.float64)
        kh, kw = kernel.shape
        if kh > ny or kw > nx:
            raise ValueError(f"kernel {kernel.shape} does not fit in field {(ny, nx)}")
        self.ny, self.nx, self.kh, self.kw = ny, nx, kh, kw
        self.oy, self.ox = ny - kh + 1, nx - kw + 1
        self.H, self.W = sfft.next_fast_len(ny), sfft.next_fast_len(nx)
        k = np.zeros((self.H, self.W))
        k[:kh, :kw] = kernel
        self._K = np.conj(sfft.rfft2(k))

    def __call__(self, field, block=48):
        f = np.asarray(field)
        if f.shape[-2:] != (self.ny, self.nx):
            raise ValueError(f"field shape {f.shape} does not end in {(self.ny, self.nx)}")
        lead = f.shape[:-2]
        flat = f.reshape((-1, self.ny, self.nx))
        out = np.empty((flat.shape[0], self.oy, self.ox), dtype=np.float64)
        for a in range(0, flat.shape[0], block):
            pad = np.zeros((min(block, flat.shape[0] - a), self.H, self.W))
            pad[:, :self.ny, :self.nx] = flat[a:a + block]
            r = sfft.irfft2(sfft.rfft2(pad) * self._K, s=(self.H, self.W))
            out[a:a + block] = r[:, :self.oy, :self.ox]
        return out.reshape(lead + (self.oy, self.ox))


def valid_correlate(field, kernel):
    """One-off helper (builds the correlator each call)."""
    field = np.asarray(field, dtype=np.float64)
    return ValidCorrelator(field.shape[-2:], kernel)(field)
