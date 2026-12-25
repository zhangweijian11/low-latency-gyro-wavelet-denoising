"""25-tap Hamming-windowed 10 Hz causal FIR low-pass filter baseline.

A symmetric 25-tap FIR filter has a native constant group delay of exactly
(25 - 1) / 2 = 12 samples (42.0 ms at 285.71 Hz, 30.0 ms at 400 Hz).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import firwin, lfilter

FIR_TAPS = 25
FIR_CUTOFF_HZ = 10.0


def fir25_taps(fs: float, cutoff_hz: float = FIR_CUTOFF_HZ) -> np.ndarray:
    """Return 25-tap unity-DC-gain Hamming-windowed low-pass FIR coefficients."""
    return firwin(FIR_TAPS, cutoff_hz, window="hamming", fs=fs, scale=True)


def fir25_lowpass(x: np.ndarray, fs: float, cutoff_hz: float = FIR_CUTOFF_HZ) -> np.ndarray:
    """Apply the causal 25-tap Hamming 10 Hz FIR filter (arrival-indexed, 12-sample delay)."""
    arr = np.asarray(x, dtype=float)
    taps = fir25_taps(fs=fs, cutoff_hz=cutoff_hz)
    return lfilter(taps, [1.0], arr, axis=0)
