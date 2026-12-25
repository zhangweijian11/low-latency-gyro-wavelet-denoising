"""Latency-aligned ATW-12 baseline (Natale et al., 2025) with 12-sample readout."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .bayes_shrink import bayes_threshold
from .noise_estimation import estimate_ggd
from .thresholds import adaptive_threshold, band_fraction, soft
from .visu_shrink import visu_threshold
from .wavelet_utils import (
    LEVEL,
    M,
    MODES,
    calibration_details,
    decompose,
    observed_variances,
    reconstruct,
)


@dataclass(frozen=True)
class ATWConfig:
    padding: str = "A"
    mode: str = "symmetric"
    calibration_mode: str = "symmetric"
    moments: str = "m24"
    frequency: str = "arithmetic"
    alignment: str = "end"
    variance: str = "ddof0"
    nonpositive: str = "zero"
    startup: str = "overlap"

    def __post_init__(self):
        options = {
            "padding": ("A", "B", "C"),
            "mode": MODES,
            "calibration_mode": MODES,
            "moments": ("m24", "m12"),
            "frequency": ("low", "high", "arithmetic", "geometric"),
            "alignment": ("end", "center"),
            "variance": ("ddof0", "ddof1", "zero_mean"),
            "nonpositive": ("zero", "floor"),
            "startup": ("overlap", "separate"),
        }
        for key, allowed in options.items():
            if getattr(self, key) not in allowed:
                raise ValueError(f"{key} must be one of {allowed}")

    @property
    def delay(self) -> int:
        return M // 2 if self.alignment == "center" else 0

    @property
    def first_filtered_index(self) -> int:
        return M if self.startup == "overlap" else 2 * M - 1

    @property
    def frequencies(self) -> np.ndarray:
        return np.array([band_fraction(i, self.frequency) for i in range(1, LEVEL + 1)])


@dataclass(frozen=True)
class ATWDelay12Config(ATWConfig):
    """ATW configuration with reconstruction readout shifted to the 12-sample target."""

    @property
    def delay(self) -> int:
        return 12


def default_atw12_config() -> ATWDelay12Config:
    cfg_path = Path(__file__).resolve().parent / "atw_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return ATWDelay12Config(**cfg)


class ModelApplicabilityError(ValueError):
    pass


def fit_window(x, config):
    x = np.asarray(x, dtype=float)
    if x.shape != (M,) or not np.isfinite(x).all():
        raise ValueError(f"Calibration requires exactly {M} finite static samples")
    d = calibration_details(x, config.calibration_mode)
    return estimate_ggd(d, config.moments), d


def validate_model(fit):
    if fit.beta <= 1:
        raise ModelApplicabilityError(f"beta={fit.beta:.6g} <= 1: MAP model not applicable")


def window_output(coeffs, threshold, config):
    filtered = [coeffs[0]] + [
        soft(d, threshold[..., j, None]) for j, d in reversed(list(enumerate(coeffs[:0:-1])))
    ]
    return reconstruct(filtered, config.padding, config.mode)[..., M - 1 - config.delay]


def _validate_timestamps(t, size):
    if t.shape != (size,) or not np.isfinite(t).all() or np.any(t[1:] <= t[:-1]):
        raise ValueError("Timestamps must be finite, matched and strictly increasing")


def replay(
    samples,
    timestamps,
    config: ATWConfig | None = None,
    batch_size: int = 256,
    *,
    baselines: bool = False,
    capture_levels: bool = False,
    allow_invalid_model: bool = True,
):
    """Batch-equivalent causal sliding-window ATW replay."""
    if config is None:
        config = default_atw12_config()
    x = np.asarray(samples, dtype=float)
    t = np.asarray(timestamps, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or batch_size < 1:
        raise ValueError("Expected a finite 1D signal and positive batch size")
    _validate_timestamps(t, x.size)
    delay = config.delay
    arrival = np.arange(delay, x.size)
    target = arrival - delay
    active = arrival >= config.first_filtered_index
    out = {
        "arrival_index": arrival,
        "sample_index": target,
        "timestamp": t[target],
        "arrival_timestamp": t[arrival],
        "filtered": active.copy(),
        "atw": x[target].copy(),
    }
    if baselines:
        out.update(bayes=x[target].copy(), visu=x[target].copy())
    if x.size < M:
        return out
    try:
        fit, d = fit_window(x[:M], config)
        out.update(fit=fit, calibration_details=d)
        validate_model(fit)
        error = None
    except ValueError as exc:
        if not allow_invalid_model:
            raise
        error = str(exc)
        d = calibration_details(x[:M], config.calibration_mode)
        out.update(calibration_details=d, calibration_error=error)
        out["atw"][active] = np.nan
        out["filtered"][active] = False
    noise_sd = np.median(np.abs(d)) / 0.6744897501960817
    if baselines and (not np.isfinite(noise_sd) or noise_sd <= 0):
        raise ValueError("Baselines require positive calibration MAD")
    out["baseline_noise_sd"] = noise_sd
    windows = sliding_window_view(x, M)
    indices = np.flatnonzero(active)
    fractions = config.frequencies
    obs_all = np.empty((indices.size, LEVEL))
    flags = np.zeros((3, LEVEL), dtype=int)
    levels = {}
    for start in range(0, indices.size, batch_size):
        ii = indices[start : start + batch_size]
        last = arrival[ii]
        c = decompose(windows[last[0] - M + 1 : last[-1] - M + 2], config.padding, config.mode)
        obs = observed_variances(c, config.variance)
        obs_all[start : start + ii.size] = obs
        if error is None:
            v = adaptive_threshold(
                obs, fit.alpha, fit.beta, fit.variance, fractions, config.nonpositive
            )
            out["atw"][ii] = window_output(c, v["T_eff"], config)
            flags += np.stack([v[key].sum(axis=0) for key in ("nonpositive", "overflow", "underflow")])
            if capture_levels:
                for k, val in v.items():
                    levels.setdefault(k, []).append(val)
        if baselines:
            out["bayes"][ii] = window_output(c, bayes_threshold(obs, noise_sd ** 2), config)
            out["visu"][ii] = window_output(c, np.full(LEVEL, visu_threshold(noise_sd, M)), config)
    out.update(
        observed_variance=obs_all,
        variance_arrival_index=arrival[indices],
        flags_by_level=flags,
        **{f"level_{k}": np.concatenate(v) for k, v in levels.items()},
    )
    return out


def atw12_replay(x: np.ndarray, fs: float, batch_size: int = 1024) -> np.ndarray:
    """Convenience wrapper returning an arrival-indexed ATW-12 array of length len(x)."""
    arr = np.asarray(x, dtype=float)
    result = replay(
        arr,
        np.arange(len(arr), dtype=float) / float(fs),
        default_atw12_config(),
        batch_size=batch_size,
        baselines=False,
        allow_invalid_model=True,
    )
    output = np.zeros(len(arr), dtype=float)
    output[result["arrival_index"]] = result["atw"]
    return output
