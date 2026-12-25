"""Reproduce Tables 4 and 5 across Conditions 1--5 of the single-axis turntable study.

Evaluates all 8 methods under a common 12-sample (30.0 ms at 400 Hz) target alignment:
  Raw, 10 Hz FIR, Kalman filter, ATW-12, Long-window SWT, Sliding-window MAD,
  Ungated method, and Proposed method.

Usage:
    python turntable_experiments/evaluate_turntable.py
    python turntable_experiments/evaluate_turntable.py --fast   # skip slow ATW-12/SWT for quick check
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.alignment import DELAY, replay_c99_1d, target_align
from baselines.atw import atw12_replay
from baselines.fir_lowpass import fir25_lowpass
from baselines.kalman_filter import kalman_filter_c99, kalman_filter_py
from baselines.sliding_mad_wavelet import sliding_mad_wavelet_replay
from baselines.swt_exp_threshold import swt_exp_replay
from turntable_experiments.condition5_segmentation import segment_condition5
from turntable_experiments.metrics import (
    FS,
    RAD_TO_DEG,
    detect_pulses,
    fit_trapezoid,
    motor_motion_windows,
    refine_padding,
    residual_band_25_90,
    spectral_band_stats,
    transition_corner_deviation,
)
from turntable_experiments.protocol import load_capture


def run_all_methods_z(z_rad: np.ndarray, include_slow: bool = True) -> dict[str, np.ndarray]:
    """Return target-aligned Z-axis angular-rate sequences in deg/s."""
    use_c99_kf = True
    try:
        kalman_filter_c99(np.zeros(16, dtype=np.float32), fs=FS, mode=1)
    except Exception:
        use_c99_kf = False

    kf_rad = kalman_filter_c99(z_rad, fs=FS, mode=1) if use_c99_kf else kalman_filter_py(z_rad, fs=FS)
    out: dict[str, np.ndarray] = {
        "Raw": z_rad.astype(float) * RAD_TO_DEG,
        "10 Hz FIR": target_align(fir25_lowpass(z_rad, fs=FS) * RAD_TO_DEG, DELAY),
        "Kalman filter": kf_rad.astype(float) * RAD_TO_DEG,
    }
    if include_slow:
        out["ATW-12"] = target_align(atw12_replay(z_rad, fs=FS) * RAD_TO_DEG, DELAY)
        out["Long-window SWT"] = target_align(
            swt_exp_replay(z_rad, level=5, stat_window=889, delay=DELAY) * RAD_TO_DEG, DELAY
        )
    out["Sliding-window MAD"] = target_align(
        sliding_mad_wavelet_replay(z_rad, fs=FS, window=81)["output"].astype(float) * RAD_TO_DEG,
        DELAY,
    )
    out["Ungated method"] = target_align(
        replay_c99_1d(z_rad, fs_hz=FS, variant=0)["output"].astype(float) * RAD_TO_DEG,
        DELAY,
    )
    out["Proposed method"] = target_align(
        replay_c99_1d(z_rad, fs_hz=FS, variant=1)["output"].astype(float) * RAD_TO_DEG,
        DELAY,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate single-axis turntable Conditions 2--5.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="Directory containing condition1..5 capture folders.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip ATW-12 and Long-window SWT for a rapid smoke run.",
    )
    args = parser.parse_args()
    include_slow = not args.fast

    c2_frames, _ = load_capture(args.data_dir / "condition2_step_fast")
    c3_frames, _ = load_capture(args.data_dir / "condition3_sway_motor")
    c4_frames, _ = load_capture(args.data_dir / "condition4_step_motor")

    c2_out = run_all_methods_z(c2_frames["gyro"][:, 2], include_slow=include_slow)
    c3_out = run_all_methods_z(c3_frames["gyro"][:, 2], include_slow=include_slow)
    c4_out = run_all_methods_z(c4_frames["gyro"][:, 2], include_slow=include_slow)

    c2_pulses = detect_pulses(c2_out["Raw"], FS)
    for p in c2_pulses:
        p["fit"] = fit_trapezoid(c2_out["Raw"], p, FS)
    refine_padding(c2_pulses, len(c2_frames), FS)

    c3_pulses = detect_pulses(c3_out["Raw"], FS)
    c4_pulses = detect_pulses(c4_out["Raw"], FS)
    c3_wins = motor_motion_windows(c3_frames["gyro"].astype(float) * RAD_TO_DEG, c3_pulses, FS)
    c4_wins = motor_motion_windows(c4_frames["gyro"].astype(float) * RAD_TO_DEG, c4_pulses, FS)

    print("\n=== Table 4: Dynamic Waveform Preservation & Continuous Vibration Suppression (Conditions 2--4) ===")
    print(f"Detected motion windows: Cond. 3 = {len(c3_wins)}, Cond. 4 = {len(c4_wins)}")
    print(
        f"{'Method':<20} {'C2 med(deg/s)':>14} {'C2 max(deg/s)':>14} "
        f"{'C3 atten(dB)':>13} {'C4 atten(dB)':>13} {'C4 RMS(deg/s)':>14}"
    )
    print("-" * 92)

    raw_c3_peaks = [spectral_band_stats(c3_out["Raw"][lo:hi], FS)["band_peak_psd"] for lo, hi in c3_wins]
    raw_c4_peaks = [spectral_band_stats(c4_out["Raw"][lo:hi], FS)["band_peak_psd"] for lo, hi in c4_wins]

    for method in c2_out:
        c3_peaks = [spectral_band_stats(c3_out[method][lo:hi], FS)["band_peak_psd"] for lo, hi in c3_wins]
        c4_stats = [spectral_band_stats(c4_out[method][lo:hi], FS) for lo, hi in c4_wins]
        c4_rms = float(np.median([s["band_rms_dps"] for s in c4_stats]))
        if method == "Raw":
            print(f"{method:<20} {'---':>14} {'---':>14} {'---':>13} {'---':>13} {c4_rms:>14.4f}")
            continue
        c2_med, c2_max = transition_corner_deviation(c2_out["Raw"], c2_out[method], c2_pulses, FS)
        c3_att = float(np.median([10.0 * np.log10(r / f) for r, f in zip(raw_c3_peaks, c3_peaks)]))
        c4_att = float(
            np.median([10.0 * np.log10(r / s["band_peak_psd"]) for r, s in zip(raw_c4_peaks, c4_stats)])
        )
        print(f"{method:<20} {c2_med:>14.4f} {c2_max:>14.4f} {c3_att:>13.2f} {c4_att:>13.2f} {c4_rms:>14.4f}")

    c5_frames, _ = load_capture(args.data_dir / "condition5_intermittent_burst")
    events, _, _ = segment_condition5(c5_frames)
    primary = [e for e in events if e["primary"]]
    steady = [e for e in primary if e["steady_window"] is not None]
    c5_out = run_all_methods_z(c5_frames["gyro"][:, 2], include_slow=include_slow)
    c5_bands = {m: residual_band_25_90(v, FS) for m, v in c5_out.items()}

    print("\n=== Table 5: Median In-Band Residual RMS under Condition 5 (deg/s) ===")
    print(f"Primary onset events = {len(primary)}, Steady strong segments = {len(steady)}")
    print(f"{'Method':<20} {'First-0.5 s':>14} {'First-1.0 s':>14} {'Steady strong':>16}")
    print("-" * 68)
    for method, band in c5_bands.items():
        r05 = float(np.median([np.sqrt(np.mean(band[e["on_index"] : e["on_index"] + 200] ** 2)) for e in primary]))
        r10 = float(np.median([np.sqrt(np.mean(band[e["on_index"] : e["on_index"] + 400] ** 2)) for e in primary]))
        rst = float(
            np.median([np.sqrt(np.mean(band[e["steady_window"][0] : e["steady_window"][1]] ** 2)) for e in steady])
        )
        print(f"{method:<20} {r05:>14.4f} {r10:>14.4f} {rst:>16.4f}")


if __name__ == "__main__":
    main()
