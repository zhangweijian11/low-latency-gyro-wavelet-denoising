"""Condition 5 objective vibration-event segmentation and dual-gating ablation.

Extracts the 12 primary intermittent vibration-onset events and 7 steady
strong-vibration segments purely from three-axis accelerometer recordings
(never referencing gating multipliers mu(n) or denoised gyroscope outputs).

Usage:
    python turntable_experiments/condition5_segmentation.py
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.alignment import DELAY, replay_c99_1d, replay_c99_3d, target_align
from turntable_experiments.metrics import (
    FS,
    RAD_TO_DEG,
    detect_pulses,
    fit_trapezoid,
    low_motion,
    refine_padding,
    residual_band_25_90,
    runs,
)
from turntable_experiments.protocol import load_capture

SEG_CONFIG = {
    "fs_hz": 400.0,
    "bandpass_order": 4,
    "bandpass_hz": (25.0, 90.0),
    "envelope_frames": 40,
    "baseline_quantile": 0.20,
    "on_floor_m_s2": 0.04,
    "on_multiplier": 5.0,
    "off_floor_m_s2": 0.02,
    "off_multiplier": 2.5,
    "on_hold_s": 0.10,
    "off_hold_s": 0.20,
    "min_event_duration_s": 0.35,
    "primary_min_abs_rate_dps": 5.0,
    "primary_min_peak_acc_m_s2": 0.10,
    "primary_min_duration_s": 0.50,
    "steady_peak_fraction": 0.60,
    "steady_floor_m_s2": 0.10,
    "steady_min_raw_s": 0.50,
    "steady_onset_guard_frames": 400,
    "steady_offset_guard_frames": 100,
    "steady_min_frames": 200,
    "steady_max_frames": 800,
}


def energy_envelope(band: np.ndarray, frames: int = 40) -> np.ndarray:
    """Sliding vector RMS envelope across 1-D or 3-axis bandpassed signals."""
    power = band * band
    if power.ndim == 2:
        power = power.sum(axis=1)
    return np.sqrt(np.maximum(0.0, ndimage.uniform_filter1d(power, size=frames, mode="nearest")))


def detect_energy_events(
    envelope: np.ndarray,
    on_th: float,
    off_th: float,
    fs: float = FS,
    on_hold_s: float = 0.10,
    off_hold_s: float = 0.20,
    min_duration_s: float = 0.35,
) -> list[dict]:
    """Hysteresis event detector with onset/offset hold and minimum duration filters."""
    if not 0.0 < off_th < on_th:
        raise ValueError("Require 0 < off_th < on_th")
    highs = [(a, b) for a, b in runs(envelope >= on_th) if b - a >= round(on_hold_s * fs)]
    lows = [(a, b) for a, b in runs(envelope <= off_th) if b - a >= round(off_hold_s * fs)]
    events: list[dict] = []
    pos = 0
    for a, _ in highs:
        if a < pos:
            continue
        ending = next(((c, d) for c, d in lows if c >= a), None)
        end = ending[0] if ending is not None else len(envelope)
        pos = ending[1] if ending is not None else len(envelope)
        if end - a >= min_duration_s * fs:
            events.append(
                {
                    "on_index": int(a),
                    "off_index": int(end),
                    "left_censored": bool(a == 0),
                    "right_censored": bool(ending is None),
                    "peak_acc_band_rms_m_s2": float(np.max(envelope[a:end])),
                }
            )
    return events


def segment_condition5(frames: np.ndarray) -> tuple[list[dict], list[dict], dict]:
    """Run full objective accelerometer-driven segmentation on Condition 5 frames."""
    gyro_dps = frames["gyro"].astype(float) * RAD_TO_DEG
    accel = frames["accel"].astype(float)
    acc_band = np.column_stack([residual_band_25_90(accel[:, j], FS) for j in range(3)])
    env = energy_envelope(acc_band, frames=SEG_CONFIG["envelope_frames"])

    low = env[env <= np.quantile(env, SEG_CONFIG["baseline_quantile"])]
    baseline = float(np.median(low))
    on_th = max(SEG_CONFIG["on_floor_m_s2"], SEG_CONFIG["on_multiplier"] * baseline)
    off_th = max(SEG_CONFIG["off_floor_m_s2"], SEG_CONFIG["off_multiplier"] * baseline)

    events = detect_energy_events(
        env,
        on_th=on_th,
        off_th=off_th,
        fs=FS,
        on_hold_s=SEG_CONFIG["on_hold_s"],
        off_hold_s=SEG_CONFIG["off_hold_s"],
        min_duration_s=SEG_CONFIG["min_event_duration_s"],
    )

    z_smooth = low_motion(gyro_dps[:, 2], FS)
    bias = float(np.median(z_smooth[np.abs(z_smooth - np.median(z_smooth[:3200])) < 1.0]))
    pulses = detect_pulses(gyro_dps[:, 2], FS)
    for p in pulses:
        p["fit"] = fit_trapezoid(gyro_dps[:, 2], p, FS)
    refine_padding(pulses, len(frames), FS)

    for i, ev in enumerate(events):
        lo, hi = ev["on_index"], ev["off_index"]
        ev["event"] = i
        ev["on_s"] = lo / FS
        ev["off_s"] = None if ev["right_censored"] else hi / FS
        ev["duration_s"] = (hi - lo) / FS
        ev["on_rate_Z_dps"] = float(np.mean(z_smooth[max(0, lo - 20) : lo + 20]) - bias)
        candidates = [
            (k, p)
            for k, p in enumerate(pulses)
            if p["fit"]["corners_s"][0] <= lo / FS <= p["fit"]["corners_s"][-1]
        ]
        ev["pulse"] = candidates[0][0] if candidates else None
        ev["pulse_complete"] = bool(candidates and candidates[0][1]["complete"])
        ev["dynamic_at_onset"] = bool(abs(ev["on_rate_Z_dps"]) >= SEG_CONFIG["primary_min_abs_rate_dps"])
        ev["strong_event"] = bool(
            ev["peak_acc_band_rms_m_s2"] >= SEG_CONFIG["primary_min_peak_acc_m_s2"]
            and ev["duration_s"] >= SEG_CONFIG["primary_min_duration_s"]
        )
        ev["primary"] = bool(
            ev["dynamic_at_onset"]
            and ev["strong_event"]
            and ev["pulse_complete"]
            and not ev["left_censored"]
            and not ev["right_censored"]
        )

        peak = float(np.max(env[lo:hi]))
        strong = env[lo:hi] >= max(SEG_CONFIG["steady_floor_m_s2"], SEG_CONFIG["steady_peak_fraction"] * peak)
        intervals = [
            (a0 + lo, b0 + lo)
            for a0, b0 in runs(strong)
            if b0 - a0 >= FS * SEG_CONFIG["steady_min_raw_s"]
        ]
        intervals = [
            (
                max(a0, lo + SEG_CONFIG["steady_onset_guard_frames"]),
                min(b0, hi - SEG_CONFIG["steady_offset_guard_frames"]),
            )
            for a0, b0 in intervals
        ]
        intervals = [(a0, b0) for a0, b0 in intervals if b0 - a0 >= SEG_CONFIG["steady_min_frames"]]
        if intervals:
            s0, t0 = max(intervals, key=lambda span: span[1] - span[0])
            t0 = min(t0, s0 + SEG_CONFIG["steady_max_frames"])
            ev["steady_window"] = (int(s0), int(t0))
        else:
            ev["steady_window"] = None

    summary = {
        "baseline_m_s2": baseline,
        "on_threshold_m_s2": on_th,
        "off_threshold_m_s2": off_th,
        "total_events": len(events),
        "primary_events": sum(1 for e in events if e["primary"]),
        "steady_segments": sum(1 for e in events if e["primary"] and e["steady_window"] is not None),
        "acc_band": acc_band,
    }
    return events, pulses, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment Condition 5 vibration events and compute paired gains.")
    parser.add_argument(
        "--capture",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "condition5_intermittent_burst",
        help="Path to Condition 5 capture directory or raw.bin.",
    )
    args = parser.parse_args()

    frames, info = load_capture(args.capture)
    assert info["link_ok"], f"Link integrity failed: {info}"
    events, _, seg = segment_condition5(frames)
    primary = [e for e in events if e["primary"]]
    steady = [e for e in primary if e["steady_window"] is not None]

    print("=== Condition 5 Accelerometer-Driven Event Segmentation ===")
    print(f"Frames decoded          : {info['frames']} ({info['duration_s']:.2f} s at {info['measured_hz']:.2f} Hz)")
    print(f"Quiet acc RMS baseline  : {seg['baseline_m_s2']:.6f} m/s^2")
    print(f"Hysteresis thresholds   : on = {seg['on_threshold_m_s2']:.6f} m/s^2, off = {seg['off_threshold_m_s2']:.6f} m/s^2")
    print(f"Primary onset events    : {len(primary)} (IDs: {[e['event'] for e in primary]})")
    print(f"Steady strong segments  : {len(steady)} (IDs: {[e['event'] for e in steady]})")

    gyro_rad = np.ascontiguousarray(frames["gyro"], dtype=np.float32)
    rep_prop = replay_c99_3d(gyro_rad, fs_hz=FS, variant=1)
    rep_ung = replay_c99_3d(gyro_rad, fs_hz=FS, variant=0)
    word_mismatches = int(np.count_nonzero(rep_prop["output"].view("<u4") != frames["nbg"].view("<u4")))
    print(f"Host C99 vs STM32 parity: {word_mismatches} word mismatches (0 ULP exact: {word_mismatches == 0})")

    z_raw = frames["gyro"][:, 2].astype(float) * RAD_TO_DEG
    z_ung = target_align(rep_ung["output"][:, 2].astype(float) * RAD_TO_DEG, DELAY)
    z_prop = target_align(rep_prop["output"][:, 2].astype(float) * RAD_TO_DEG, DELAY)
    z_a4 = target_align(
        replay_c99_1d(gyro_rad[:, 2], fs_hz=FS, variant=1)["approximation"].astype(float) * RAD_TO_DEG,
        DELAY,
    )

    band_raw = residual_band_25_90(z_raw, FS)
    band_ung = residual_band_25_90(z_ung, FS)
    band_prop = residual_band_25_90(z_prop, FS)
    band_a4 = residual_band_25_90(z_a4, FS)
    acc_band = seg["acc_band"]

    def seg_rms(vec: np.ndarray, lo: int, hi: int) -> float:
        s = vec[lo:hi]
        return float(np.sqrt(np.mean(s * s)))

    def acc_vec_rms(lo: int, hi: int) -> float:
        s = acc_band[lo:hi]
        return float(np.sqrt(np.mean(np.sum(s * s, axis=1))))

    for win_name, width in [("First 0.5 s", 200), ("First 1.0 s", 400)]:
        r_raw, r_ung, r_prop, gains, acc_r = [], [], [], [], []
        for e in primary:
            lo = e["on_index"]
            hi = lo + width
            u = seg_rms(band_ung, lo, hi)
            p = seg_rms(band_prop, lo, hi)
            r_raw.append(seg_rms(band_raw, lo, hi))
            r_ung.append(u)
            r_prop.append(p)
            gains.append(20.0 * np.log10(u / p))
            acc_r.append(acc_vec_rms(lo, hi))
        q1, med, q3 = np.percentile(gains, [25, 50, 75], method="linear")
        med_ung = float(np.median(r_ung))
        med_prop = float(np.median(r_prop))
        red_pct = 100.0 * (1.0 - med_prop / med_ung)
        print(f"\n[{win_name}] (n = {len(primary)} events):")
        print(f"  Median 3-axis acc RMS : {np.median(acc_r):.4f} m/s^2")
        print(f"  Median residual RMS   : Raw={np.median(r_raw):.4f}, Ungated={med_ung:.4f}, Proposed={med_prop:.4f} deg/s (reduction {red_pct:.2f}%)")
        print(f"  Paired gain G_nu      : median={med:.2f} dB, IQR={q3 - q1:.2f} dB (all positive: {all(g > 0 for g in gains)})")

    st_raw, st_ung, st_prop, st_a4, st_diff, st_acc = [], [], [], [], [], []
    for e in steady:
        lo, hi = e["steady_window"]
        st_raw.append(seg_rms(band_raw, lo, hi))
        st_ung.append(seg_rms(band_ung, lo, hi))
        st_prop.append(seg_rms(band_prop, lo, hi))
        st_a4.append(seg_rms(band_a4, lo, hi))
        st_diff.append(seg_rms(band_prop - band_a4, lo, hi))
        st_acc.append(acc_vec_rms(lo, hi))
    print(f"\n[Steady strong vibration] (n = {len(steady)} segments):")
    print(f"  Median 3-axis acc RMS : {np.median(st_acc):.4f} m/s^2")
    print(
        f"  Median residual RMS   : Raw={np.median(st_raw):.4f}, Ungated={np.median(st_ung):.4f}, "
        f"Proposed={np.median(st_prop):.4f}, A4-only={np.median(st_a4):.4f} deg/s"
    )
    print(f"  Max |Proposed - A4|   : {max(st_diff):.2e} deg/s")


if __name__ == "__main__":
    main()
