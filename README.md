# Low-Latency Wavelet Denoising for MEMS Gyroscopes Based on Adaptive Block Thresholding

Official companion repository for the paper:

> **Low-latency wavelet denoising for MEMS gyroscopes based on adaptive block thresholding**  
> **Weijian Zhang** and **Chong Li**  
> *Department of Automation and Measurement and Control, College of Engineering, Ocean University of China, Qingdao 266061, China*

**Funding:** National Natural Science Foundation of China (Grant No. U2541224).

---

## Overview

Compact marine platforms frequently experience spectral overlap between rapid platform maneuvers and continuous or intermittent hull-borne mechanical vibrations. This repository provides the production single-precision C99 embedded implementation, the 99 precomputed fixed-delay synthesis weights and derivation script, all simulation suite waveform definitions and comparison baselines, and the 400 Hz single-axis turntable and 1-hour static experimental datasets with event-segmentation and evaluation scripts.

## Repository Structure

```text
.
├── c99_embedded/                  # Single-precision C99 embedded denoiser + host replay demo
│   ├── include/gyro_wavelet_nbg.h
│   ├── src/gyro_wavelet_nbg.c     # Frozen STM32U575 production kernel (6.79 KiB RAM / 3 axes)
│   ├── demo_replay.c              # Minimal host verification & 0-ULP capture parity checker
│   ├── host_bridge.c              # Optional ctypes batch wrapper for Python scripts
│   └── Makefile
├── weights/                       # Offline 4-level half-axis inverse-transform synthesis weights
│   ├── generate_synthesis_weights.py
│   └── synthesis_weights_99.csv   # 99 weights (43 A4 + 56 D1--D4) with float32 & IEEE-754 hex
├── simulation/                    # BROAD empirical-noise simulation suites (Section 4)
│   ├── broad_noise_manifest.json  # Exact indices of 11 segments x 3 axes = 33 noise sequences
│   ├── waveforms.py               # Overall (165), transient (264), narrowband (330/freq) suites
│   └── run_simulation.py          # Delay-aligned evaluation script (Tables 1 & 2)
├── baselines/                     # Complete comparison baselines & 12-sample delay alignment
│   ├── alignment.py               # Common 12-sample FIFO/target alignment + C99 ctypes loader
│   ├── fir_lowpass.py             # 25-tap Hamming-windowed 10 Hz FIR (12-sample group delay)
│   ├── kalman_filter.py           # Constant-angular-acceleration Kalman filter (Joseph form)
│   ├── kalman_anf_c99/            # Single-precision C99 Kalman filter & ANF reference
│   ├── atw/                       # Latency-aligned ATW-12 (7-level db4, 889-sample window)
│   ├── swt_exp_threshold.py       # 5-level sym4 889-pt right-reflected exp-threshold SWT
│   └── sliding_mad_wavelet.py     # 81-sample causal sliding-window MAD 4-level wavelet
└── turntable_experiments/         # 400 Hz single-axis turntable & 1-h static data (Section 5)
    ├── data/                      # Conditions 1--5 raw.bin + 1-h static raw.bin.gz.part00--03
    ├── protocol.py                # 56-byte CRC-16/CCITT-FALSE packet parser
    ├── metrics.py                 # Trapezoidal corner deviation, Welch PSD, overlapping ADEV
    ├── condition5_segmentation.py # Objective 25--90 Hz acc-envelope hysteresis segmentation
    ├── evaluate_turntable.py      # Reproduces Tables 4 and 5 (Conditions 2--5)
    └── evaluate_static_1h.py      # Reproduces 1-h static 0-ULP parity, STD, ARW, and BI
```

## Key Algorithm Parameters

| Parameter | Symbol / Value | Description |
| :--- | :--- | :--- |
| Decomposition depth | $J = 4$ | Four-level redundant wavelet decomposition on the half-axis |
| Fixed output delay | 12 samples | 30.0 ms at $f_s = 400\text{ Hz}$; 42.0 ms at $f_s = 2000/7 \approx 285.71\text{ Hz}$ |
| Combined synthesis terms | 99 terms | 43 $A_4$ + 56 $D_1\text{--}D_4$ ($M_1=2, M_2=8, M_3=19, M_4=27$), support $[n-57, n]$ |
| Boundary variance correction | $\gamma_0 = 32/45,\ \gamma_1 = 72/55,\ \gamma_2 = 32/33$ | Equalizes white-noise variance across boundary, transition, and interior states |
| Cold-start schedule | $n = 0\text{--}80$ | $n=0\text{--}48$: $q=1.0,\ \mu=1$; $n=49$: $q_{\mathrm{cold}}$ & dual gate on; $n\ge 50$: Tukey update; $n=80$: 32-pt ring turnover |
| Tukey outlier cutoff | $c_0 = 3.5$ | Zeroes weight when $U_j(n) \ge c_0^2 = 12.25$ |
| Tukey step size | $\eta_T = 0.0434$ | Frozen recursive variance update step size |
| Tukey consistency factor | $c_T = 1.4050$ | Truncation-bias correction $\mathbb{E}[w(U)]/\mathbb{E}[Uw(U)]$ under $\mathcal{N}(0,1)$ |
| Anti-stagnation smoothing | $\tau_{\mathrm{stag}} = 0.15186\text{ s}$ | $\alpha_{\mathrm{stag}} = \exp(-1/(\tau_{\mathrm{stag}} f_s)) = 0.9837$ at 400 Hz; floor $w^{\mathrm{eff}} \ge 0.01$ if $\bar{r}_j > 0.99$ |
| Level-4 variance clamp | $\tau_{\mathrm{slow}} = 1.0\text{ s}$ | $\alpha_{\mathrm{slow}} = 0.9975$ at 400 Hz; $q_4 \in [0.5\,q_{\mathrm{slow}},\, 1.8\,q_{\mathrm{slow}}]$ |
| Base shrinkage thresholds | $\lambda_1 = 2.5758^2 \approx 6.6347$, $\lambda_3 = 12.8382$ | 35 single-point terms ($\chi_1^2$ 99%) and 21 three-point blocks ($\chi_3^2$ 99.5%) |
| Dual-gate energy threshold | $E_{\mathrm{th}} = 6.1474$ | 32-sample normalized $D_2+D_3$ energy gate (Imhof nominal $P_{\mathrm{FA}} = 3.505 \times 10^{-5}$) |
| Inter-scale ratio gate | $\psi_{\mathrm{r}}(n) = \operatorname{clip}(4(0.4 - \rho(n)), 0, 1)$ | Suppresses threshold elevation during platform maneuvers; $\mu(n) \in [1, 3]$ |
| Three-axis RAM footprint | 6948 bytes (6.79 KiB) | Single-precision C99 `gyro_wavelet3_ctx`; 760 bytes read-only constant tables |

---

## Quick Start

### 1. Build and Verify the Single-Precision C99 Implementation

Compile with strict IEEE-754 single-precision discipline (`-ffp-contract=off -fno-fast-math`):

```bash
cd c99_embedded
gcc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
    -Iinclude src/gyro_wavelet_nbg.c demo_replay.c -o demo_replay -lm
./demo_replay
```

Or build both the CLI demo and the shared library used by Python reproduction scripts:

```bash
cd c99_embedded
make all
./demo_replay
# Verify 0-ULP bit-exact parity against STM32U575 Condition 5 online packets:
./demo_replay ../turntable_experiments/data/condition5_intermittent_burst/raw.bin
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Regenerate and Verify the 99 Synthesis Weights

```bash
python weights/generate_synthesis_weights.py --verify-c99
```

This derives all 99 terms offline from the four-level half-axis inverse transform, verifies exact equivalence against recursive reconstruction and bit-exact IEEE-754 parity with `c99_embedded/src/gyro_wavelet_nbg.c`, and exports `weights/synthesis_weights_99.csv`.

### 4. Reproduce Single-Axis Turntable and 1-Hour Static Experiments (Section 5)

```bash
# Condition 5 objective event segmentation (12 onset events, 7 steady segments) & paired gains
python turntable_experiments/condition5_segmentation.py

# Conditions 2--5 multi-method benchmark (Tables 4 and 5)
python turntable_experiments/evaluate_turntable.py

# 1-hour static 0-ULP parity, STD reduction, white-region ARW, and equivalent BI
python turntable_experiments/evaluate_static_1h.py
```

### 5. Reproduce Empirical-Noise Simulations (Section 4)

The BROAD benchmark dataset is not redistributed here. Download trials `01_undisturbed_slow_rotation_A.hdf5`, `06_undisturbed_fast_rotation_A.hdf5`, and `19_undisturbed_slow_combined_240s.hdf5` from the official BROAD repository:

- **DOI**: https://doi.org/10.14279/depositonce-12033

Place the HDF5 files in `simulation/data/broad_hdf5/` and run:

```bash
python simulation/run_simulation.py --broad-dir simulation/data/broad_hdf5
```

To run a fast synthetic smoke verification without downloading BROAD:

```bash
python simulation/run_simulation.py --smoke
```

---

## Citation

If you find this code or dataset useful in your research, please cite:

```bibtex
@article{Zhang2026WaveletGyro,
  author  = {Zhang, Weijian and Li, Chong},
  title   = {Low-latency wavelet denoising for MEMS gyroscopes based on adaptive block thresholding},
  journal = {To be updated upon publication},
  year    = {2026},
  doi     = {To be updated upon publication}
}
```

## License

This project is released under the [MIT License](LICENSE).
