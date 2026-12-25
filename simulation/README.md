# Simulation Suites Using Empirical BROAD Gyroscope Noise

This directory provides the waveform definitions and delay-aligned evaluation scripts for the three simulation suites reported in Section 4 of the manuscript:

1. **Overall denoising suite (`S_MAIN5`)**: 5 reference waveforms (`Blocks`, `Step`, `Heavisine`, `Trap_50ms`, `Sway`) $\times$ 33 empirical noise sequences = **165 test cases**.
2. **Transient-preservation suite (`S_TRANS`)**: raised-cosine start--stop (`onoff`) and direction-reversal (`reversal`) pulses of amplitude $0.1\text{ rad/s} \approx 5.73^{\circ}/\mathrm{s}$, 10%--90% rise time 10 ms, and half-amplitude widths of 20, 50, 150, and 400 ms $\times$ 33 noise sequences = **264 test cases**.
3. **Short-duration narrowband interference suite (`S_NB`)**: sinusoidal bursts (0.5 s flat plateau + 20 ms raised-cosine ramps on 4 s stationary sequences) at 28 Hz ($6.000\text{ mrad/s}$) and 38 Hz ($9.321\text{ mrad/s}$) across 10 deterministic initial phases $\times$ 33 noise sequences = **330 test cases per frequency**.

## Official BROAD Dataset Placement

The BROAD raw HDF5 files are **not** redistributed in this repository. Please download the dataset from the official repository:

- **DOI**: https://doi.org/10.14279/depositonce-12033
- **GitHub**: https://github.com/dlaidig/broad

Place the three undisturbed trials listed in `broad_noise_manifest.json` under `simulation/data/broad_hdf5/`:

```text
simulation/data/broad_hdf5/
├── 01_undisturbed_slow_rotation_A.hdf5
├── 06_undisturbed_fast_rotation_A.hdf5
└── 19_undisturbed_slow_combined_240s.hdf5
```

Trial 26 contains external physical vibration excitation and is excluded from the pure noise pool. Each calibration prefix (`[0, 889)`) and 2857-sample test segment (exact indices in `broad_noise_manifest.json`) is demeaned per axis; excluding the 889-sample prefix and a shared 24-sample trailing margin yields 2833 scored samples per sequence under a common 12-sample output delay (42.0 ms at $f_s = 2000/7 \approx 285.71\text{ Hz}$).

## Running

```bash
# Quick synthetic smoke verification (no external dataset required)
python simulation/run_simulation.py --smoke

# Full reproduction on official BROAD HDF5 files
python simulation/run_simulation.py --broad-dir simulation/data/broad_hdf5
```
