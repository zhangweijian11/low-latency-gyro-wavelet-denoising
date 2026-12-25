"""Five-level sym4 stationary wavelet transform (SWT) with right-boundary
reflection, 889-sample causal sliding-window per-level MAD noise estimation,
and exponential shrinkage (Zheng-type thresholding) under 12-sample delay.
"""
from __future__ import annotations

from functools import lru_cache
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pywt
from scipy.special import expit

WAVELET = pywt.Wavelet("sym4")
MAD_NORMAL = 0.6744897501960817
DEFAULT_LEVEL = 5
DEFAULT_WINDOW = 889
DEFAULT_DELAY = 12


def _shrink_exp(x: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """Exponential shrinkage rule: sign(x) * (|x| - 2*lam*sigmoid(-(|x|/lam - 1)^2))."""
    x_arr, lam = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(threshold, dtype=float))
    mag = np.abs(x_arr)
    active = (mag > lam) & np.isfinite(lam) & (lam > 0.0)
    out = np.where(lam == 0.0, x_arr, 0.0)
    ratio = np.minimum(mag[active] / lam[active] - 1.0, 1.0e6)
    out[active] = np.sign(x_arr[active]) * (mag[active] - 2.0 * lam[active] * expit(-(ratio ** 2)))
    return out


def _mad(x: np.ndarray, axis: int = -1) -> np.ndarray:
    vals = np.moveaxis(np.asarray(x, dtype=float), axis, -1)
    full = ~np.isnan(vals).any(axis=-1)
    if vals.ndim == 1:
        center = np.median(vals) if full else np.nanmedian(vals)
        dev = np.abs(vals - center)
        return (np.median(dev) if full else np.nanmedian(dev)) / MAD_NORMAL
    center = np.empty(vals.shape[:-1], dtype=float)
    center[full] = np.median(vals[full], axis=-1)
    center[~full] = np.nanmedian(vals[~full], axis=-1)
    dev = np.abs(vals - center[..., None])
    out = np.empty(vals.shape[:-1], dtype=float)
    out[full] = np.median(dev[full], axis=-1)
    out[~full] = np.nanmedian(dev[~full], axis=-1)
    return out / MAD_NORMAL


def _sparse_fir(x: np.ndarray, taps: np.ndarray, stride: int = 1) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    for k, tap in enumerate(taps):
        lag = k * stride
        if lag == 0:
            out += tap * x
        elif lag < x.shape[-1]:
            out[..., lag:] += tap * x[..., :-lag]
    return out


@lru_cache(maxsize=None)
def _swt_kernels(level: int) -> tuple[np.ndarray, ...]:
    low = np.array([1.0], dtype=float)
    kernels = []
    dec_lo = np.asarray(WAVELET.dec_lo, dtype=float) / np.sqrt(2.0)
    dec_hi = np.asarray(WAVELET.dec_hi, dtype=float) / np.sqrt(2.0)
    for j in range(level):
        stride = 1 << j
        h = np.zeros(7 * stride + 1, dtype=float)
        g = np.zeros_like(h)
        h[::stride] = dec_lo
        g[::stride] = dec_hi
        kernels.append(np.convolve(low, g))
        low = np.convolve(low, h)
    return tuple(kernels)


def swt_exp_replay(
    x: np.ndarray,
    level: int = DEFAULT_LEVEL,
    stat_window: int = DEFAULT_WINDOW,
    delay: int = DEFAULT_DELAY,
    batch_size: int = 2048,
) -> np.ndarray:
    """Run causal 5-level sym4 889-sample right-reflected exponential-threshold SWT."""
    sig = np.asarray(x, dtype=float)
    if sig.ndim != 1 or len(sig) <= stat_window or not np.isfinite(sig).all():
        raise ValueError(f"Expected finite 1-D input of length > {stat_window}")

    n_total = len(sig)
    kernels = _swt_kernels(level)
    radius = len(kernels[-1]) - 1
    left = radius + delay
    dec_lo = np.asarray(WAVELET.dec_lo, dtype=float) / np.sqrt(2.0)
    dec_hi = np.asarray(WAVELET.dec_hi, dtype=float) / np.sqrt(2.0)

    details = []
    approx = sig.copy()
    for j in range(level):
        d = _sparse_fir(approx, dec_hi, 1 << j)
        approx = _sparse_fir(approx, dec_lo, 1 << j)
        details.append(d)

    arrivals = np.arange(stat_window, n_total)
    n_active = len(arrivals)
    arrival_out = np.full(n_total, np.nan, dtype=float)
    arrival_out[delay:stat_window] = sig[: stat_window - delay]

    histories = []
    for j in range(level):
        h = details[j].copy()
        h[: len(kernels[j]) - 1] = np.nan
        histories.append(h)

    windows_all = sliding_window_view(sig, stat_window)[1:]

    for lo in range(0, n_active, batch_size):
        hi = min(n_active, lo + batch_size)
        batch_arrivals = arrivals[lo:hi]
        batch_windows = windows_all[lo:hi]

        thresholds = np.empty((hi - lo, level), dtype=float)
        for j in range(level):
            vals = sliding_window_view(histories[j], stat_window)[batch_arrivals - stat_window + 1]
            obs_var = np.nanvar(vals, axis=1)
            noise_var = _mad(vals, axis=-1) ** 2
            sig_sd = np.sqrt(np.maximum(obs_var - noise_var, 0.0))
            thresholds[:, j] = np.divide(
                noise_var,
                sig_sd,
                out=np.full_like(noise_var, np.inf),
                where=sig_sd > 0.0,
            )

        future_reflected = batch_windows[:, -np.arange(1, radius + 1)]
        extended = np.concatenate((batch_windows[:, -left - 1 :], future_reflected), axis=-1)

        y_batch = sig[batch_arrivals - delay].copy()
        a_ext = extended
        for j in range(level):
            d_ext = _sparse_fir(a_ext, dec_hi, 1 << j)
            a_ext = _sparse_fir(a_ext, dec_lo, 1 << j)
            k_j = kernels[j]
            d_slice = d_ext[:, left - delay : left - delay + len(k_j)]
            correction = _shrink_exp(d_slice, thresholds[:, j, None]) - d_slice
            y_batch += np.einsum("ij,j->i", correction, k_j)

        arrival_out[batch_arrivals] = y_batch

    return arrival_out
