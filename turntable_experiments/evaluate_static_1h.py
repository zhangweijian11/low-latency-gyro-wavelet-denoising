"""Evaluate the 1-hour static acquisition (1,440,324 frames at 400 Hz).

Verifies 0-ULP host-vs-STM32 replay parity across all 3 axes and reproduces
the overall STD reduction, median 10 s local STD reduction, white-noise-region
ARW, and 1--300 s equivalent bias instability reported in Section 5.1.

Usage:
    python turntable_experiments/evaluate_static_1h.py
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.alignment import replay_c99_3d
from turntable_experiments.metrics import FS, RAD_TO_DEG, overlapping_adev
from turntable_experiments.protocol import load_capture


def arw_and_bi(z_rad: np.ndarray, fs: float = FS) -> tuple[float, float]:
    ms = np.unique(np.r_[np.rint(np.geomspace(1, 120000, 70)).astype(int), 400, 4000])
    tau = ms / fs
    av = np.array([overlapping_adev(z_rad, int(m)) for m in ms])
    slope = np.gradient(np.log(av), np.log(tau))

    white = (tau >= 0.1) & (tau <= 10.0) & (slope >= -0.65) & (slope <= -0.35)
    edges = np.diff(np.r_[False, white, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    arw_deg_sqrt_h = float("nan")
    if len(starts):
        j = int(np.argmax(ends - starts))
        lo, hi = int(starts[j]), int(ends[j])
        if hi - lo >= 3:
            arw_deg_sqrt_h = float(np.median(av[lo:hi] * np.sqrt(tau[lo:hi])) * RAD_TO_DEG * 60.0)

    cands = np.flatnonzero(tau >= 1.0)
    j_min = int(cands[np.argmin(av[cands])])
    bi_deg_h = float(av[j_min] / 0.664 * RAD_TO_DEG * 3600.0)
    return arw_deg_sqrt_h, bi_deg_h


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 1-hour static acquisition and Allan metrics.")
    parser.add_argument(
        "--capture",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "static_1h",
        help="Path to static_1h capture folder (containing raw.bin or raw.bin.gz).",
    )
    args = parser.parse_args()

    frames, info = load_capture(args.capture)
    assert info["link_ok"], f"Static capture link check failed: {info}"
    gyro = np.ascontiguousarray(frames["gyro"], dtype=np.float32)
    rep = replay_c99_3d(gyro, fs_hz=FS, variant=1)

    word_mismatches = int(np.count_nonzero(rep["output"].view("<u4") != frames["nbg"].view("<u4")))
    q12_mismatches = int(np.count_nonzero(rep["mu_q12"] != frames["mu"]))
    print("=== 1-Hour Static Test (1,440,324 frames, 3600.81 s at 400 Hz) ===")
    print(f"Host C99 vs STM32 parity: {word_mismatches} float32 mismatches, {q12_mismatches} Q12 mu mismatches")

    raw_steady = gyro[38:-12].astype(np.float64)
    prop_steady = rep["output"][50:].astype(np.float64)

    print(
        f"\n{'Axis':<6} {'STD red.(%)':>12} {'10s STD red.(%)':>16} "
        f"{'ARW raw':>11} {'ARW prop':>11} {'BI raw':>10} {'BI prop':>10}"
    )
    print("-" * 82)
    for ax_i, ax_name in enumerate("XYZ"):
        r = raw_steady[:, ax_i]
        p = prop_steady[:, ax_i]
        std_red = 100.0 * (1.0 - p.std(ddof=1) / r.std(ddof=1))
        loc_r = float(np.median(r[:1440000].reshape(360, 4000).std(axis=1, ddof=1)))
        loc_p = float(np.median(p[:1440000].reshape(360, 4000).std(axis=1, ddof=1)))
        loc_red = 100.0 * (1.0 - loc_p / loc_r)
        arw_r, bi_r = arw_and_bi(r, FS)
        arw_p, bi_p = arw_and_bi(p, FS)
        print(
            f"{ax_name:<6} {std_red:>12.2f} {loc_red:>16.2f} "
            f"{arw_r:>11.4f} {arw_p:>11.4f} {bi_r:>10.3f} {bi_p:>10.3f}"
        )


if __name__ == "__main__":
    main()
