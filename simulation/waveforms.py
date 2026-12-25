"""Simulation reference waveform definitions for the three evaluation suites.

All waveforms are generated in rad/s at fs = 2000/7 Hz (~285.71 Hz) to match
the BROAD gyroscope units; reported RMSE figures in the paper are converted to
deg/s via 180 / pi.

Suites:
1. Overall denoising suite (S_MAIN5):
   5 waveforms x 33 empirical noise sequences = 165 test cases.
   Waveforms: Blocks, Step, Heavisine, Trap_50ms, Sway (2857 samples each).
2. Transient-preservation suite (S_TRANS):
   4 half-amplitude widths (20, 50, 150, 400 ms) x 2 modes (onoff, reversal)
   x 33 noise sequences = 264 test cases.
   Raised-cosine edges (10%--90% rise time = 10 ms), amplitude 0.1 rad/s
   (~5.73 deg/s), 5 s duration.
3. Short-duration narrowband interference suite (S_NB):
   2 frequencies (28 Hz at 6.000 mrad/s, 38 Hz at 6*sigma0 = 9.3214 mrad/s)
   x 10 initial phases x 33 noise sequences = 330 test cases per frequency.
   Nominal 0.5 s flat plateau + 20 ms raised-cosine ramps on 4 s sequences.
"""
from __future__ import annotations

import numpy as np

FS = 2000.0 / 7.0
PREFIX = 889
TAIL = 24
MAIN5_LENGTH = 2857
SIGMA0_RAD_S = 0.0015535731393883717
RAD_TO_DEG = 180.0 / np.pi

MAIN5_NAMES = ("Blocks", "Step", "Heavisine", "Trap_50ms", "Sway")
TRANS_WIDTHS_MS = (20, 50, 150, 400)
TRANS_MODES = ("onoff", "reversal")
NB_FREQUENCIES_HZ = (28, 38)
NB_PHASE_SEED = 202601
NB_NUM_PHASES = 10


def sample(seconds: float, fs: float = FS) -> int:
    """Convert time in seconds to sample count using Python round (ties-to-even)."""
    return int(round(float(seconds) * fs))


def narrowband_phases() -> np.ndarray:
    """Return the 10 deterministic initial phases in [0, 2*pi)."""
    return np.random.default_rng(NB_PHASE_SEED).uniform(0.0, 2.0 * np.pi, NB_NUM_PHASES)


def narrowband_amplitude_rad_s(frequency_hz: int) -> float:
    """Return peak burst amplitude in rad/s (6.000 mrad/s at 28 Hz; 9.3214 mrad/s at 38 Hz)."""
    if frequency_hz == 28:
        return 0.006
    if frequency_hz == 38:
        return 6.0 * SIGMA0_RAD_S
    raise ValueError(f"Unsupported narrowband frequency: {frequency_hz} Hz")


def raised_pulse(n: int, onset: int, width: int, edge: int, amplitude: float) -> np.ndarray:
    """Raised-cosine pulse whose total support [onset, onset + width] includes both edges."""
    r = np.arange(n, dtype=float) - float(onset)
    y = np.zeros(n, dtype=float)
    active = (r >= 0.0) & (r <= float(width))
    y[active] = amplitude
    left = active & (r < float(edge))
    right = active & (r > float(width - edge))
    y[left] *= 0.5 * (1.0 - np.cos(np.pi * r[left] / float(edge)))
    y[right] *= 0.5 * (1.0 - np.cos(np.pi * (float(width) - r[right]) / float(edge)))
    return y


def _standard_signal(name: str, t: np.ndarray, duration: float = 10.0, scale: float = 1000.0):
    u = np.clip(np.asarray(t, dtype=float) / duration, 0.0, 1.0)
    if name == "blocks":
        locations = np.array([0.10, 0.13, 0.15, 0.23, 0.25, 0.40, 0.44, 0.65, 0.76, 0.78, 0.81])
        heights = np.array([4.0, -5.0, 3.0, -4.0, 5.0, -4.2, 2.1, 4.3, -3.1, 2.1, -4.2])
        x = ((u[:, None] >= locations) @ heights) * 3.0e-4
    elif name == "step":
        locations = np.array([0.2, 0.4, 0.6, 0.8])
        x = np.sum(u[:, None] >= locations, axis=1) * 5.0e-4
    elif name == "heavisine":
        locations = np.array([0.30, 0.72])
        x = (4.0 * np.sin(4.0 * np.pi * u) - np.sign(u - 0.30) - np.sign(0.72 - u)) * 2.0e-4
    else:
        raise ValueError(f"Unknown standard signal: {name}")
    return x * scale, locations * duration


def main5_waveform(name: str, n: int = MAIN5_LENGTH, fs: float = FS) -> dict:
    """Generate one of the five overall-denoising reference waveforms in rad/s."""
    t = np.arange(n, dtype=float) / fs
    if name == "Sway":
        x = 0.030 * (
            0.6 * np.sin(2.0 * np.pi * 0.18 * t)
            + 0.3 * np.sin(2.0 * np.pi * 0.42 * t + 0.7)
            + 0.15 * (1.0 + 0.5 * np.sin(2.0 * np.pi * 0.10 * t)) * np.sin(2.0 * np.pi * 0.95 * t)
        )
        intervals = np.empty((0, 2), dtype=float)
    elif name == "Trap_50ms":
        rise = 0.050
        x = (
            0.020 * np.clip((t - 2.0) / rise, 0.0, 1.0)
            - 0.040 * np.clip((t - 4.5) / rise, 0.0, 1.0)
            + 0.020 * np.clip((t - 7.5) / rise, 0.0, 1.0)
        )
        intervals = np.array([(a, a + rise) for a in (2.0, 4.5, 7.5)], dtype=float)
    elif name in ("Blocks", "Step", "Heavisine"):
        y_deg, jumps = _standard_signal(name.lower(), t, duration=10.0, scale=1000.0)
        x = np.deg2rad(y_deg)
        intervals = np.column_stack((jumps, jumps))
    else:
        raise ValueError(f"Unknown MAIN5 waveform: {name}")

    edges = [{"time_s": float(0.5 * (a + b))} for a, b in intervals]
    return {"truth": x, "extra": np.zeros(n, dtype=float), "edges": edges, "nb_interval": None, "n": n}


def transient_waveform(mode: str, width_ms: int, fs: float = FS) -> dict:
    """Generate raised-cosine start--stop (onoff) or direction-reversal (reversal) pulse."""
    if mode not in TRANS_MODES:
        raise ValueError(f"Unknown transient mode: {mode}")
    n = sample(5.0, fs)
    x = np.zeros(n, dtype=float)
    edge_s = 0.01 / (1.0 - 2.0 * np.arccos(0.8) / np.pi)
    edge_n = max(1, sample(edge_s, fs))
    width_n = sample(width_ms / 1000.0, fs)
    total_n = width_n + edge_n
    onset = sample(1.0, fs)
    edges = []

    if mode == "onoff":
        x = raised_pulse(n, onset, total_n, edge_n, 0.1)
        edges = [
            {"time_s": (onset + edge_n / 2.0) / fs},
            {"time_s": (onset + total_n - edge_n / 2.0) / fs},
        ]
    else:
        for start, sign in ((onset, 1.0), (sample(3.0, fs), -1.0)):
            x += raised_pulse(n, start, total_n, edge_n, sign * 0.1)
            second = start + width_n
            x += raised_pulse(n, second, total_n, edge_n, -sign * 0.1)
            edges.extend(
                [
                    {"time_s": (start + edge_n / 2.0) / fs},
                    {"time_s": (second + edge_n / 2.0) / fs},
                    {"time_s": (second + total_n - edge_n / 2.0) / fs},
                ]
            )
    return {"truth": x, "extra": np.zeros(n, dtype=float), "edges": edges, "nb_interval": None, "n": n}


def narrowband_burst(frequency_hz: int, phase_rad: float, fs: float = FS) -> dict:
    """Generate short-duration narrowband sinusoidal burst on a 4 s stationary sequence."""
    n = sample(4.0, fs)
    t = np.arange(n, dtype=float) / fs
    onset = sample(2.0, fs)
    edge = sample(0.02, fs)
    width = sample(0.5, fs) + 2 * edge
    amp = narrowband_amplitude_rad_s(frequency_hz)
    envelope = raised_pulse(n, onset, width, edge, amp)
    extra = envelope * np.sin(2.0 * np.pi * float(frequency_hz) * t + float(phase_rad))
    return {
        "truth": np.zeros(n, dtype=float),
        "extra": extra,
        "edges": [],
        "nb_interval": (onset, onset + width),
        "n": n,
    }
