"""Causal constant-angular-acceleration Kalman filter baseline.

State vector: [omega, angular_acceleration], with transition matrix
F = [[1, dt], [0, 1]], observation matrix H = [1, 0], and continuous-white-jerk
discretized process covariance Q = q * [[dt^3/3, dt^2/2], [dt^2/2, dt]] where
q * dt^3 / R = 1e-4 and R = sigma0^2.

Outputs have zero look-ahead (age = 0); for common 12-sample delay evaluation,
pass outputs through ``alignment.fifo_delay(y, 12)`` (equivalently scoring age-0
outputs directly at target timestamps).
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import numpy as np

DEFAULT_NOISE_SIGMA_RAD_S = 0.0015535731393883717
DEFAULT_KF_RATIO = 1.0e-4


def kalman_filter_py(
    x: np.ndarray,
    fs: float,
    noise_sigma: float = DEFAULT_NOISE_SIGMA_RAD_S,
    q_ratio: float = DEFAULT_KF_RATIO,
) -> np.ndarray:
    """Single-precision scalar Joseph-form Kalman filter matching kalman_anf_c99/baselines.c."""
    f32 = np.float32
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError("Expected finite 1-D input sequence")

    r_var = f32(f32(noise_sigma) * f32(noise_sigma))
    dt = f32(f32(1.0) / f32(fs))
    dt2 = f32(dt * dt)
    dt3 = f32(dt2 * dt)
    q = f32(f32(f32(q_ratio) * r_var) / dt3)
    q00 = f32(f32(q * dt3) / f32(3.0))
    q01 = f32(f32(q * dt2) / f32(2.0))
    q11 = f32(q * dt)

    omega = f32(0.0)
    accel = f32(0.0)
    p00 = r_var
    p01 = f32(0.0)
    p11 = f32(r_var / dt2)
    initialized = False

    out = np.empty_like(arr)
    for i, sample in enumerate(arr):
        if not initialized:
            omega = sample
            initialized = True
            out[i] = omega
            continue
        omega = f32(omega + f32(dt * accel))
        a = f32(f32(f32(p00 + f32(f32(2.0) * f32(dt * p01))) + f32(dt2 * p11)) + q00)
        b = f32(f32(p01 + f32(dt * p11)) + q01)
        c = f32(p11 + q11)
        den = f32(a + r_var)
        k0 = f32(a / den)
        k1 = f32(b / den)
        innov = f32(sample - omega)
        omega = f32(omega + f32(k0 * innov))
        accel = f32(accel + f32(k1 * innov))
        l_val = f32(f32(1.0) - k0)
        p00 = f32(f32(f32(l_val * l_val) * a) + f32(f32(k0 * k0) * r_var))
        p01 = f32(f32(l_val * f32(b - f32(k1 * a))) + f32(f32(k0 * k1) * r_var))
        p11 = f32(
            f32(f32(c - f32(f32(2.0) * f32(k1 * b))) + f32(f32(k1 * k1) * a))
            + f32(f32(k1 * k1) * r_var)
        )
        out[i] = omega
    return out


@lru_cache(maxsize=1)
def load_c99_baselines_library(auto_build: bool = True) -> ctypes.CDLL:
    """Load (or compile) the C99 KF/ANF baseline shared library."""
    cdir = Path(__file__).resolve().parent / "kalman_anf_c99"
    shlib_name = "baselines.dll" if os.name == "nt" else "libbaselines.so"
    shlib = cdir / shlib_name
    if not shlib.is_file():
        if not auto_build:
            raise FileNotFoundError(f"Baseline shared library not found at {shlib}")
        cmd = [
            "gcc",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-shared",
        ]
        if os.name != "nt":
            cmd.append("-fPIC")
        cmd += ["-I.", "baselines.c", "-o", shlib_name]
        subprocess.run(cmd, cwd=cdir, check=True)
    lib = ctypes.CDLL(str(shlib))
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    lib.theory_baseline_replay.argtypes = [ptr, ctypes.c_int, ctypes.c_float, ctypes.c_int, ptr]
    lib.theory_baseline_replay.restype = ctypes.c_int
    return lib


def kalman_filter_c99(x: np.ndarray, fs: float, mode: int = 1) -> np.ndarray:
    """Run the exact C99 baseline replay (mode=0: ANF, mode=1: Kalman filter)."""
    lib = load_c99_baselines_library(auto_build=True)
    arr = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty_like(arr)
    rc = lib.theory_baseline_replay(arr, len(arr), float(fs), int(mode), out)
    if rc != 0:
        raise RuntimeError(f"theory_baseline_replay failed with code {rc}")
    return out
