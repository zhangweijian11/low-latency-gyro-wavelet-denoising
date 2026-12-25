"""Turntable dynamic fidelity, spectral attenuation, and static Allan metrics."""
from __future__ import annotations

import numpy as np
from scipy import ndimage, optimize, signal

FS = 400.0
RAD_TO_DEG = 180.0 / np.pi


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open (start, end) index intervals of contiguous True runs."""
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def low_motion(x: np.ndarray, fs: float = FS) -> np.ndarray:
    """Zero-phase 3rd-order 8 Hz Butterworth low-pass filter for pulse isolation."""
    sos = signal.butter(3, 8.0, fs=fs, output="sos")
    return signal.sosfiltfilt(sos, np.asarray(x, dtype=float))


def detect_pulses(x_dps: np.ndarray, fs: float = FS) -> list[dict]:
    """Isolate trapezoidal angular-rate pulses via low-pass threshold detection."""
    smooth = low_motion(x_dps, fs)
    bias = float(np.median(smooth[: min(len(smooth), int(fs))]))
    z = smooth - bias
    threshold = max(1.0, 0.05 * float(np.quantile(np.abs(z), 0.98)))
    active = ndimage.binary_closing(np.abs(z) > threshold, iterations=int(0.05 * fs))
    active_runs = runs(active)
    pulses: list[dict] = []
    for a, b in active_runs:
        if b - a < 0.35 * fs:
            continue
        pre = max((e for s, e in active_runs if e <= a), default=0)
        post = min((s for s, e in active_runs if s >= b), default=len(x_dps))
        pulses.append(
            {
                "start": int(a),
                "end": int(b),
                "direction": int(np.sign(np.mean(z[a:b]))),
                "peak_dps": float(np.max(np.abs(z[a:b]))),
                "pre_rest_s": (a - pre) / fs,
                "post_rest_s": (post - b) / fs,
                "complete": bool(a - pre >= fs and post - b >= fs),
            }
        )
    return pulses


def trap_model(t: np.ndarray, start: float, rise: float, hold: float, fall: float, amp: float, offset: float):
    return offset + amp * np.minimum(
        np.clip((t - start) / rise, 0.0, 1.0),
        np.clip((start + rise + hold + fall - t) / fall, 0.0, 1.0),
    )


def fit_trapezoid(x_dps: np.ndarray, pulse: dict, fs: float = FS) -> dict:
    """Locate the four acceleration/deceleration corners via robust soft_l1 trapezoidal fitting."""
    a, b, direction = pulse["start"], pulse["end"], pulse["direction"]
    lo, hi = max(0, a - int(0.7 * fs)), min(len(x_dps), b + int(0.7 * fs))
    t = np.arange(lo, hi, dtype=float) / fs
    y = direction * np.asarray(x_dps[lo:hi], dtype=float)
    amp = float(np.quantile(y, 0.85) - np.median(y[: min(100, len(y))]))
    duration = (b - a) / fs
    initial = [
        a / fs - 0.05,
        max(0.1, duration * 0.25),
        max(0.05, duration * 0.5),
        max(0.1, duration * 0.25),
        max(1.0, amp),
        float(np.median(y[:100])),
    ]
    fit = optimize.least_squares(
        lambda q: trap_model(t, *q) - y,
        initial,
        bounds=([lo / fs, 0.03, 0.0, 0.03, 0.5, -20.0], [a / fs + 0.3, 5.0, 10.0, 5.0, 200.0, 20.0]),
        loss="soft_l1",
        f_scale=0.3,
        max_nfev=300,
    )
    s, r, h, f, v, o = fit.x
    corners = [float(s), float(s + r), float(s + r + h), float(s + r + h + f)]
    return {
        "corners_s": corners,
        "accel_dps2": float(v / r),
        "decel_dps2": float(v / f),
        "plateau_dps": float(v),
        "offset_dps": float(direction * o),
        "direction": direction,
        "angle_deg": float(v * (h + 0.5 * (r + f))),
        "fit_success": bool(fit.success),
    }


def refine_padding(pulses: list[dict], n_samples: int, fs: float = FS) -> list[dict]:
    """Verify >= 1.0 s quiet rest padding before and after each fitted trapezoidal pulse."""
    for i, p in enumerate(pulses):
        prev_end = pulses[i - 1]["fit"]["corners_s"][-1] if i > 0 else 0.0
        next_start = pulses[i + 1]["fit"]["corners_s"][0] if i + 1 < len(pulses) else (n_samples - 1) / fs
        p["pre_rest_s"] = p["fit"]["corners_s"][0] - prev_end
        p["post_rest_s"] = next_start - p["fit"]["corners_s"][-1]
        p["complete"] = bool(p["complete"] and p["pre_rest_s"] >= 1.0 and p["post_rest_s"] >= 1.0)
    return pulses


def transition_corner_deviation(raw_dps: np.ndarray, filt_dps: np.ndarray, pulses: list[dict], fs: float = FS):
    """Compute pulse-level max absolute deviation within +/- 80 ms of the four corners."""
    pulse_worst = []
    for p in pulses:
        if not p["complete"]:
            continue
        corners = p["fit"]["corners_s"]
        lo = int(np.floor((corners[0] - 1.0) * fs))
        hi = int(np.ceil((corners[-1] + 1.0) * fs))
        t = np.arange(lo, hi, dtype=float) / fs
        ref = raw_dps[lo:hi]
        y = filt_dps[lo:hi]
        corner_peaks = []
        for c in corners:
            mask = np.abs(t - c) <= 0.08
            corner_peaks.append(float(np.nanmax(np.abs(y[mask] - ref[mask]))))
        pulse_worst.append(max(corner_peaks))
    return float(np.median(pulse_worst)), float(np.max(pulse_worst))


def motor_motion_windows(gyro_dps_3d: np.ndarray, pulses: list[dict], fs: float = FS) -> list[tuple[int, int]]:
    """Extract non-overlapping 2 s (800-sample) motion windows during continuous vibration."""
    z = gyro_dps_3d[:, 2]
    sos = signal.butter(4, [55.0, 62.0], btype="bandpass", fs=fs, output="sos")
    band = signal.sosfiltfilt(sos, z)
    env = np.sqrt(np.maximum(0.0, ndimage.uniform_filter1d(band * band, size=400)))
    baseline = float(np.sqrt(np.mean(band[: min(3200, len(band))] ** 2)))
    threshold = max(0.15, 5.0 * baseline)
    active = env > threshold
    sustained = [(a, b) for a, b in runs(active) if b - a >= int(fs)]
    onset = sustained[0][0] if sustained else None
    stable = np.zeros(len(z), dtype=bool)
    if onset is not None:
        stable[onset + 800 :] = True
        stable &= active
    motion = np.zeros(len(z), dtype=bool)
    for p in pulses:
        motion[p["start"] : p["end"]] = True
    mask = stable & motion
    size = int(2.0 * fs)
    return [(i, i + size) for a, b in runs(mask) for i in range(a, b - size + 1, size // 2)]


def spectral_band_stats(x_dps: np.ndarray, fs: float = FS) -> dict:
    """800-sample Hann-windowed linearly detrended periodogram stats over 55--62 Hz."""
    nperseg = min(800, len(x_dps))
    f, p = signal.welch(
        np.asarray(x_dps, dtype=float),
        fs=fs,
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="linear",
        window="hann",
        scaling="density",
    )
    target = (f >= 55.0) & (f <= 62.0)
    df = f[1] - f[0]
    weights = np.maximum(0.0, np.minimum(f + df / 2.0, 62.0) - np.maximum(f - df / 2.0, 55.0))
    return {
        "band_peak_psd": float(np.max(p[target])),
        "band_rms_dps": float(np.sqrt(np.sum(p * weights))),
        "f": f,
        "psd": p,
    }


def residual_band_25_90(x: np.ndarray, fs: float = FS) -> np.ndarray:
    """4th-order zero-phase Butterworth bandpass filter over 25--90 Hz."""
    arr = np.asarray(x, dtype=float)
    valid = np.flatnonzero(np.isfinite(arr))
    out = np.full(arr.shape, np.nan, dtype=float)
    if len(valid) < 100:
        raise ValueError("Insufficient finite samples for 25--90 Hz bandpass filtering")
    lo, hi = int(valid[0]), int(valid[-1]) + 1
    sos = signal.butter(4, [25.0, 90.0], btype="bandpass", fs=fs, output="sos")
    out[lo:hi] = signal.sosfiltfilt(sos, arr[lo:hi], axis=0)
    return out


def overlapping_adev(x: np.ndarray, m: int) -> float:
    """Overlapping Allan deviation for cluster size m samples."""
    arr = np.asarray(x, dtype=np.float64)
    if not 1 <= m <= len(arr) // 2:
        raise ValueError("Cluster factor m outside data support")
    s = np.concatenate(([0.0], np.cumsum(arr)))
    d = s[2 * m :] - 2.0 * s[m:-m] + s[: -2 * m]
    return float(np.sqrt(np.mean(d * d) / 2.0) / m)
