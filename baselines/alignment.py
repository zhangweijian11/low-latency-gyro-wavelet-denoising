"""Common 12-sample delay alignment utilities and C99 proposed-method ctypes loader."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import numpy as np

DELAY = 12


def fifo_delay(y: np.ndarray, delay: int = DELAY) -> np.ndarray:
    """Delay an age-0 causal stream by ``delay`` samples via a FIFO buffer."""
    arr = np.asarray(y)
    out = np.zeros_like(arr)
    if delay == 0:
        out[...] = arr
    elif delay < len(arr):
        out[delay:] = arr[:-delay]
    return out


def target_align(y_arrival: np.ndarray, delay: int = DELAY) -> np.ndarray:
    """Map arrival-indexed output (estimating target n - delay) to target index t."""
    arr = np.asarray(y_arrival, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    if delay == 0:
        out[...] = arr
    elif delay < len(arr):
        out[:-delay] = arr[delay:]
    return out


@lru_cache(maxsize=1)
def load_c99_library(auto_build: bool = True) -> ctypes.CDLL:
    """Load (and optionally compile) the C99 shared library from c99_embedded/."""
    repo_root = Path(__file__).resolve().parent.parent
    cdir = repo_root / "c99_embedded"
    shlib_name = "gyro_wavelet_nbg.dll" if os.name == "nt" else "libgyro_wavelet_nbg.so"
    shlib = cdir / shlib_name
    if not shlib.is_file():
        if not auto_build:
            raise FileNotFoundError(
                f"C99 shared library not found at {shlib}. Run `make shared` inside c99_embedded/."
            )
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
        cmd += [
            "-Iinclude",
            "src/gyro_wavelet_nbg.c",
            "host_bridge.c",
            "-o",
            shlib_name,
            "-lm",
        ]
        subprocess.run(cmd, cwd=cdir, check=True)

    lib = ctypes.CDLL(str(shlib))
    f32_ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    u8_ptr = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    u16_ptr = np.ctypeslib.ndpointer(dtype=np.uint16, flags="C_CONTIGUOUS")

    lib.gw_replay_1d.argtypes = [
        f32_ptr,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        f32_ptr,
        f32_ptr,
        f32_ptr,
        f32_ptr,
        u8_ptr,
    ]
    lib.gw_replay_1d.restype = ctypes.c_int

    lib.gw_replay_3d.argtypes = [
        f32_ptr,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        f32_ptr,
        f32_ptr,
        u16_ptr,
        u8_ptr,
    ]
    lib.gw_replay_3d.restype = ctypes.c_int
    return lib


def replay_c99_1d(x: np.ndarray, fs_hz: float, variant: int = 1) -> dict[str, np.ndarray]:
    """Run single-precision C99 gyro_wavelet_step on a 1-D sequence.

    variant:
        0 = GW_BASE_TUKEY (ungated ablation)
        1 = GW_BASE_TUKEY_NBG (proposed method)
    """
    lib = load_c99_library(auto_build=True)
    x_f32 = np.ascontiguousarray(x, dtype=np.float32)
    n = len(x_f32)
    y = np.empty(n, dtype=np.float32)
    noise = np.empty((n, 4), dtype=np.float32)
    mu = np.empty(n, dtype=np.float32)
    approx = np.empty(n, dtype=np.float32)
    valid = np.empty(n, dtype=np.uint8)
    rc = lib.gw_replay_1d(x_f32, n, float(fs_hz), int(variant), y, noise, mu, approx, valid)
    if rc != 0:
        raise RuntimeError(f"gw_replay_1d failed with code {rc}")
    return {"output": y, "noise": noise, "mu": mu, "approximation": approx, "valid": valid}


def replay_c99_3d(x: np.ndarray, fs_hz: float = 400.0, variant: int = 1) -> dict[str, np.ndarray]:
    """Run single-precision C99 gyro_wavelet3_step on an (N, 3) sequence."""
    lib = load_c99_library(auto_build=True)
    x_f32 = np.ascontiguousarray(x, dtype=np.float32)
    if x_f32.ndim != 2 or x_f32.shape[1] != 3:
        raise ValueError("Expected shape (N, 3)")
    n = len(x_f32)
    y = np.empty((n, 3), dtype=np.float32)
    mu = np.empty((n, 3), dtype=np.float32)
    mu_q12 = np.empty(n, dtype=np.uint16)
    valid = np.empty(n, dtype=np.uint8)
    rc = lib.gw_replay_3d(x_f32, n, float(fs_hz), int(variant), y, mu, mu_q12, valid)
    if rc != 0:
        raise RuntimeError(f"gw_replay_3d failed with code {rc}")
    return {"output": y, "mu": mu, "mu_q12": mu_q12, "valid": valid}
