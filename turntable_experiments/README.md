# Single-Axis Turntable and 1-Hour Static Experiments

This directory contains the 400 Hz ICM-45686 / STM32U575 experimental datasets, binary packet parser, Condition 5 vibration-event segmentation script, and benchmark evaluation scripts for Section 5 of the manuscript.

## Datasets (`data/`)

All recordings were acquired synchronously at 400 Hz (gyroscope full-scale $\pm 2000^{\circ}/\mathrm{s}$, accelerometer $\pm 16g$) in a 56-byte CRC-16/CCITT-FALSE binary packet format (`protocol.py`) logging raw three-axis gyroscope (`rad/s`), online STM32U575 denoised output (`rad/s`), three-axis accelerometer (`m/s^2`), max-axis Q12 $\mu(n)$, and DWT cycle counts.

| Directory | Manuscript Condition | Angular Range | Rate ($^\circ/\mathrm{s}$) | Accel. ($^\circ/\mathrm{s}^2$) | Vibration | Duration (s) | File Size |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| `condition1_sway_slow/` | Condition 1 | $10^\circ\text{--}50^\circ$ | 20 | 20 | Vibration-free | 91.41 | 1.96 MB (`raw.bin`) |
| `condition2_step_fast/` | Condition 2 | $10^\circ\text{--}110^\circ$ | 60 | 100 | Vibration-free | 91.41 | 1.96 MB (`raw.bin`) |
| `condition3_sway_motor/` | Condition 3 | $10^\circ\text{--}50^\circ$ | 20 | 20 | Continuous | 91.41 | 1.96 MB (`raw.bin`) |
| `condition4_step_motor/` | Condition 4 | $10^\circ\text{--}110^\circ$ | 60 | 100 | Continuous | 91.41 | 1.96 MB (`raw.bin`) |
| `condition5_intermittent_burst/` | Condition 5 | $10^\circ\text{--}110^\circ$ | 15 | 15 | Intermittent | 181.38 | 3.88 MB (`raw.bin`) |
| `static_1h/` | 1-h Static Test | Static | 0 | 0 | Vibration-free | 3600.81 | 4 $\times$ 9.29 MB (`raw.bin.gz.part00`--`03`)* |

\* The uncompressed 1-hour static capture (`1,440,324` frames) is 76.93 MB (above GitHub's 50 MB recommended file-size threshold). It is stored losslessly as four gzip chunks (`raw.bin.gz.part00`--`raw.bin.gz.part03`, 37.16 MB total); `protocol.load_capture()` reassembles and reads them automatically with exact SHA-256 parity against the uncompressed recording.

## Condition 5 Objective Event Segmentation (`condition5_segmentation.py`)

To segment intermittent vibration bursts without referencing gating multipliers $\mu(n)$ or denoised gyroscope outputs, three-axis accelerometer signals are filtered with a 4th-order zero-phase Butterworth bandpass filter over 25--90 Hz (`scipy.signal.sosfiltfilt`) and converted to a 40-sample (100 ms) sliding vector RMS envelope:

- Quiet baseline $b_0$: median of the lowest 20% envelope values.
- Hysteresis thresholds: `on = max(0.04, 5.0 * b_0)` (held $\ge 0.10\text{ s}$ / 40 frames), `off = max(0.02, 2.5 * b_0)` (held $\ge 0.20\text{ s}$ / 80 frames), minimum burst duration $\ge 0.35\text{ s}$ (140 frames).
- Primary onset event criteria: $|\omega_Z| \ge 5.0^{\circ}/\mathrm{s}$ at onset, peak accelerometer band RMS $\ge 0.10\text{ m/s}^2$, duration $\ge 0.50\text{ s}$, complete quiet-padded trapezoidal traverse, uncensored $\rightarrow$ **12 primary onset events** (IDs `0, 1, 2, 4, 6, 8, 9, 11, 12, 15, 16, 18`).
- Steady strong-vibration segment criteria: envelope $\ge \max(0.10, 0.60 \times \text{event peak})$ for $\ge 0.50\text{ s}$, clipped to `[on + 400, off - 100]` with remaining length $\ge 200$ frames (capped at 800 frames) $\rightarrow$ **7 steady strong-vibration segments** (IDs `2, 6, 8, 11, 12, 16, 18`).

## Running

```bash
# Condition 5 segmentation, 0-ULP parity check, and paired dual-gating gains
python turntable_experiments/condition5_segmentation.py

# Conditions 2--5 multi-method comparison (Tables 4 and 5)
python turntable_experiments/evaluate_turntable.py

# 1-hour static 0-ULP parity, STD reduction, ARW, and equivalent BI
python turntable_experiments/evaluate_static_1h.py
```
