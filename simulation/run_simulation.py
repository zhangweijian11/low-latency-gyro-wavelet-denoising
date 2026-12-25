"""Reproduce simulation validation tables (Tables 1 and 2 of the manuscript).

Evaluates all methods under a common 12-sample output delay (42.0 ms at
fs = 2000/7 Hz) across:
  1. Overall denoising suite: 5 waveforms x 33 BROAD noise sequences = 165 cases
  2. Transient-preservation suite: 4 widths x 2 modes x 33 sequences = 264 cases
  3. Narrowband interference suite: 10 phases x 33 sequences = 330 cases each at 28 & 38 Hz

Place the official BROAD HDF5 files (DOI: 10.14279/depositonce-12033) in
`simulation/data/broad_hdf5/` and run:
    python simulation/run_simulation.py

For a quick synthetic smoke check without downloading BROAD:
    python simulation/run_simulation.py --smoke
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.alignment import DELAY, fifo_delay, replay_c99_1d
from baselines.atw import atw12_replay
from baselines.fir_lowpass import fir25_lowpass
from baselines.kalman_filter import kalman_filter_c99, kalman_filter_py
from simulation.waveforms import (
    FS,
    MAIN5_LENGTH,
    MAIN5_NAMES,
    NB_FREQUENCIES_HZ,
    PREFIX,
    RAD_TO_DEG,
    SIGMA0_RAD_S,
    TAIL,
    TRANS_MODES,
    TRANS_WIDTHS_MS,
    main5_waveform,
    narrowband_burst,
    narrowband_phases,
    transient_waveform,
)


def load_broad_noise_pool(broad_dir: Path, manifest_path: Path) -> list[dict]:
    """Load and demean the 33 axis-specific BROAD noise sequences (11 segments x 3 axes)."""
    import h5py

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cal_start, cal_stop = manifest["calibration_prefix_range"]
    gyr_key = manifest["hdf5_gyro_dataset"]

    trial_cache: dict[str, np.ndarray] = {}
    pool: list[dict] = []

    for seg in manifest["segments"]:
        h5_path = broad_dir / seg["hdf5_file"]
        if not h5_path.is_file():
            raise FileNotFoundError(
                f"Missing BROAD HDF5 trial: {h5_path}\n"
                f"Download the BROAD dataset from {manifest['doi']} and place the HDF5 files in {broad_dir}"
            )
        if seg["trial"] not in trial_cache:
            with h5py.File(h5_path, "r") as f:
                trial_cache[seg["trial"]] = np.asarray(f[gyr_key], dtype=float)
        gyro = trial_cache[seg["trial"]]
        cal_block = gyro[cal_start:cal_stop]
        test_block = gyro[seg["start"] : seg["stop"]]
        for ax_idx, ax_name in enumerate(seg["axes"]):
            cal = cal_block[:, ax_idx] - cal_block[:, ax_idx].mean()
            raw = test_block[:, ax_idx] - test_block[:-TAIL, ax_idx].mean()
            pool.append(
                {
                    "name": f"{seg['trial']}_{seg['start']}_{ax_name}",
                    "cal": cal,
                    "raw": raw,
                }
            )
    assert len(pool) == 33, f"Expected 33 empirical noise sequences, got {len(pool)}"
    return pool


def synthetic_smoke_pool(n_axes: int = 2) -> list[dict]:
    """Generate synthetic Gaussian white noise sequences for CI/smoke verification."""
    rng = np.random.default_rng(20260401)
    pool = []
    for i in range(n_axes):
        cal = rng.normal(0.0, SIGMA0_RAD_S, PREFIX)
        raw = rng.normal(0.0, SIGMA0_RAD_S, MAIN5_LENGTH)
        cal -= cal.mean()
        raw -= raw[:-TAIL].mean()
        pool.append({"name": f"synthetic_white_{i}", "cal": cal, "raw": raw})
    return pool


def run_methods_1d(x: np.ndarray, methods: list[str], use_c99_kf: bool = True) -> dict[str, np.ndarray]:
    """Evaluate selected methods on 1-D input x (rad/s) and return arrival-indexed outputs."""
    out: dict[str, np.ndarray] = {}
    if "Raw" in methods:
        out["Raw"] = fifo_delay(x, DELAY)
    if "FIR_10Hz" in methods:
        out["FIR_10Hz"] = fir25_lowpass(x, fs=FS)
    if "Kalman" in methods:
        kf = kalman_filter_c99(x, fs=FS, mode=1) if use_c99_kf else kalman_filter_py(x, fs=FS)
        out["Kalman"] = fifo_delay(kf.astype(float), DELAY)
    if "ATW-12" in methods:
        out["ATW-12"] = atw12_replay(x, fs=FS)
    if "Ungated" in methods:
        out["Ungated"] = replay_c99_1d(x, fs_hz=FS, variant=0)["output"].astype(float)
    if "Proposed" in methods:
        out["Proposed"] = replay_c99_1d(x, fs_hz=FS, variant=1)["output"].astype(float)
    return out


def score_aligned(y_arrival: np.ndarray, n: int) -> np.ndarray:
    """Extract delay-aligned scored targets (length n - TAIL, skipping 889-sample prefix)."""
    return np.asarray(y_arrival, dtype=float)[PREFIX + DELAY : PREFIX + DELAY + n - TAIL]


def evaluate_suites(noise_pool: list[dict], methods: list[str], nb_methods: list[str], smoke: bool = False) -> None:
    phases = narrowband_phases()[:2] if smoke else narrowband_phases()
    widths = (50,) if smoke else TRANS_WIDTHS_MS
    use_c99_kf = True
    try:
        kalman_filter_c99(np.zeros(16, dtype=np.float32), fs=FS, mode=1)
    except Exception:
        use_c99_kf = False

    snr_gains: dict[str, list[float]] = {m: [] for m in methods}
    for name in MAIN5_NAMES:
        wf = main5_waveform(name)
        n = wf["n"]
        truth = wf["truth"][:-TAIL]
        for noise in noise_pool:
            base = np.r_[noise["cal"], np.resize(noise["raw"], n)]
            x = np.r_[np.zeros(PREFIX), wf["truth"]] + base
            raw_err = base[PREFIX : PREFIX + n - TAIL]
            raw_mse = float(np.mean(raw_err * raw_err))
            outputs = run_methods_1d(x, methods, use_c99_kf=use_c99_kf)
            for m, y_arr in outputs.items():
                y = score_aligned(y_arr, n)
                mse = float(np.mean((y - truth) ** 2))
                snr_gains[m].append(10.0 * np.log10(raw_mse / mse) if mse > 0 else float("nan"))

    trans_rmses: dict[str, list[float]] = {m: [] for m in methods}
    for w_ms in widths:
        for mode in TRANS_MODES:
            wf = transient_waveform(mode, w_ms)
            n = wf["n"]
            truth = wf["truth"][:-TAIL]
            t = np.arange(n - TAIL, dtype=float) / FS
            mask = np.zeros(len(t), dtype=bool)
            for edge in wf["edges"]:
                mask |= np.abs(t - edge["time_s"]) <= 0.025
            for noise in noise_pool:
                base = np.r_[noise["cal"], np.resize(noise["raw"], n)]
                x = np.r_[np.zeros(PREFIX), wf["truth"]] + base
                outputs = run_methods_1d(x, methods, use_c99_kf=use_c99_kf)
                for m, y_arr in outputs.items():
                    err = score_aligned(y_arr, n) - truth
                    trans_rmses[m].append(float(np.sqrt(np.mean(err[mask] ** 2))) * RAD_TO_DEG)

    nb_rmses: dict[int, dict[str, list[float]]] = {
        f: {m: [] for m in nb_methods} for f in NB_FREQUENCIES_HZ
    }
    for freq in NB_FREQUENCIES_HZ:
        for phi in phases:
            wf = narrowband_burst(freq, float(phi))
            n = wf["n"]
            lo, hi = wf["nb_interval"]
            hi = min(hi, n - TAIL)
            for noise in noise_pool:
                base = np.r_[noise["cal"], np.resize(noise["raw"], n)]
                x = base + np.r_[np.zeros(PREFIX), wf["extra"]]
                outputs = run_methods_1d(x, nb_methods, use_c99_kf=use_c99_kf)
                for m, y_arr in outputs.items():
                    y = score_aligned(y_arr, n)
                    nb_rmses[freq][m].append(float(np.sqrt(np.mean(y[lo:hi] ** 2))) * RAD_TO_DEG)

    print("\n=== Table 1: Overall Denoising and Transient-Preservation Performance ===")
    print(f"Noise pool: {len(noise_pool)} sequences ({'smoke synthetic' if smoke else 'BROAD empirical'})")
    print(f"{'Method':<14} {'Avg Delta-SNR (dB)':>20} {'Trans-Neighborhood RMSE (deg/s)':>34}")
    print("-" * 70)
    for m in methods:
        snr_str = "---" if m == "Raw" else f"{np.mean(snr_gains[m]):.2f}"
        rmse_val = float(np.mean(trans_rmses[m]))
        print(f"{m:<14} {snr_str:>20} {rmse_val:>34.4f}")

    print("\n=== Table 2: Short-Duration Narrowband Interference Residual RMSE (deg/s) ===")
    print(f"{'Method':<14} {'28 Hz RMSE (deg/s)':>22} {'38 Hz RMSE (deg/s)':>22}")
    print("-" * 60)
    for m in nb_methods:
        r28 = float(np.mean(nb_rmses[28][m]))
        r38 = float(np.mean(nb_rmses[38][m]))
        print(f"{m:<14} {r28:>22.4f} {r38:>22.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce BROAD empirical-noise simulation suites.")
    parser.add_argument(
        "--broad-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "broad_hdf5",
        help="Directory containing official BROAD HDF5 files.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast synthetic white-noise smoke check without requiring BROAD HDF5 files.",
    )
    args = parser.parse_args()

    manifest_path = Path(__file__).resolve().parent / "broad_noise_manifest.json"
    if args.smoke:
        pool = synthetic_smoke_pool(n_axes=2)
    else:
        pool = load_broad_noise_pool(args.broad_dir, manifest_path)

    methods = ["Raw", "FIR_10Hz", "Kalman", "ATW-12", "Ungated", "Proposed"]
    nb_methods = ["Raw", "ATW-12", "Ungated", "Proposed"]
    evaluate_suites(pool, methods, nb_methods, smoke=args.smoke)


if __name__ == "__main__":
    main()
