"""81-sample causal sliding-window MAD wavelet baseline.

Shares the exact four-level half-axis redundant wavelet framework, 99 synthesis
weights, boundary-state-dependent variance correction, and neighborhood-based
block non-negative Garrote shrinkage with the proposed method, while replacing
the recursive Tukey biweight variance estimator in levels 1--3 with an 81-sample
causal sliding-window MAD variance estimator.
"""
from __future__ import annotations

import math
import numpy as np

from weights.generate_synthesis_weights import build_synthesis_plan

_SQRT2 = math.sqrt(2.0)
_GW_LOW = np.float32(_SQRT2 / 2.0)
_GW_CT = (
    np.array([5, -11, 4, 4, -1, -1], dtype=np.float64) * (_SQRT2 / 16.0),
    np.array([-4, 11, -9, 1, 1], dtype=np.float64) * (_SQRT2 / 24.0),
    np.array([-1, -1, 8, -8, 1, 1], dtype=np.float64) * (_SQRT2 / 16.0),
)
_GW_CT_F32 = tuple(np.asarray(c, dtype=np.float32) for c in _GW_CT)
_GW_INV_C = np.array(
    [math.sqrt(32.0 / 45.0), math.sqrt(72.0 / 55.0), math.sqrt(32.0 / 33.0)],
    dtype=np.float32,
)
_GW_INV_C2 = np.array([32.0 / 45.0, 72.0 / 55.0, 32.0 / 33.0], dtype=np.float32)
_LAMBDA1_SQ = np.float32(2.5758 ** 2)
_LAMBDA3 = np.float32(12.8382)
_MAD_NORMAL = np.float32(0.67448975)
_EPS = np.float32(1.0e-18)

DEFAULT_MAD_WINDOW = 81


def sliding_mad_wavelet_replay(
    x: np.ndarray,
    fs: float = 400.0,
    window: int = DEFAULT_MAD_WINDOW,
) -> dict[str, np.ndarray]:
    """Run the 81-sample causal sliding-window MAD four-level half-axis wavelet baseline."""
    f32 = np.float32
    sig = np.asarray(x, dtype=np.float32)
    n_total = len(sig)
    if sig.ndim != 1 or not np.isfinite(sig).all():
        raise ValueError("Expected finite 1-D input sequence")

    a_levels = np.zeros((5, n_total), dtype=np.float32)
    a_levels[0] = sig
    idx = np.arange(n_total, dtype=np.int64)
    for j in range(1, 5):
        stride = 1 << (j - 1)
        prev = a_levels[j - 1]
        shifted = prev[np.maximum(0, idx - stride)]
        a_levels[j] = f32(_GW_LOW * prev + _GW_LOW * shifted)

    d_state = np.zeros((4, 3, n_total), dtype=np.float32)
    for j in range(1, 5):
        stride = 1 << (j - 1)
        prev = a_levels[j - 1]
        for p in range(3):
            taps = _GW_CT_F32[p]
            acc = np.zeros(n_total, dtype=np.float32)
            for k, tap in enumerate(taps):
                acc = acc + tap * prev[np.maximum(0, idx - k * stride)]
            d_state[j - 1, p] = acc

    obs_abs = np.abs(d_state[:3, 0, :] * _GW_INV_C[0]).astype(np.float32)
    alpha_slow = f32(math.exp(-1.0 / float(fs)))
    one_minus_alpha = f32(f32(1.0) - alpha_slow)

    noise = np.ones((n_total, 4), dtype=np.float32)
    slow = f32(1.0)
    cold_buf = np.zeros(50, dtype=np.float32)
    ring = np.zeros((3, window), dtype=np.float32)

    for n in range(n_total):
        slot = n % window
        ring[:, slot] = obs_abs[:, n]
        if n < 50:
            cold_buf[n] = obs_abs[0, n]
            if n == 49:
                s = np.sort(cold_buf)
                med = f32(f32(0.5) * f32(s[24] + s[25]))
                sd = f32(med / _MAD_NORMAL)
                q_cold = max(f32(sd * sd), _EPS)
                noise[n, :] = q_cold
                slow = q_cold
            else:
                noise[n, :] = f32(1.0)
        else:
            count = min(n + 1, window)
            for j in range(3):
                vals = np.sort(ring[j, :count])
                if count & 1:
                    med = vals[count >> 1]
                else:
                    med = f32(f32(0.5) * f32(vals[count // 2 - 1] + vals[count // 2]))
                sd = f32(med / _MAD_NORMAL)
                noise[n, j] = max(f32(sd * sd), _EPS)
            slow = f32(f32(alpha_slow * slow) + f32(one_minus_alpha * noise[n, 0]))
            noise[n, 3] = min(f32(f32(1.8) * slow), max(f32(f32(0.5) * slow), noise[n, 0]))

    plan = build_synthesis_plan(J=4, delay=12)["rows"]

    def get_detail(level_j: int, offset: int) -> np.ndarray:
        step = 1 << (level_j - 1)
        state = min(2, (-offset) // step)
        write_idx = idx + offset + state * step
        vals = d_state[level_j - 1, state, np.clip(write_idx, 0, n_total - 1)].copy()
        vals[write_idx < 0] = f32(0.0)
        return vals

    def get_energy(level_j: int, offset: int) -> np.ndarray:
        step = 1 << (level_j - 1)
        state = min(2, (-offset) // step)
        v = get_detail(level_j, offset)
        return f32(v * v) * _GW_INV_C2[state]

    approx_out = np.zeros(n_total, dtype=np.float32)
    detail_out = np.zeros(n_total, dtype=np.float32)

    for row in plan:
        w = row["_f32"]
        off = row["offset_from_arrival"]
        j = row["level"]
        if j == 0:
            approx_out = approx_out + w * a_levels[4, np.maximum(0, idx + off)]
            continue
        stride_blk = 1 << j
        if j <= 3 and off + stride_blk <= 0:
            q_blk = get_energy(j, off - stride_blk) + get_energy(j, off) + get_energy(j, off + stride_blk)
            lam = _LAMBDA3
        else:
            q_blk = get_energy(j, off)
            lam = _LAMBDA1_SQ
        gain = np.maximum(f32(0.0), f32(1.0) - (lam * noise[:, j - 1]) / (q_blk + _EPS))
        detail_out = detail_out + w * (gain * get_detail(j, off))

    y = (approx_out + detail_out).astype(np.float32)
    y[:12] = np.nan
    return {"output": y, "noise": noise, "approximation": approx_out, "details": detail_out}
