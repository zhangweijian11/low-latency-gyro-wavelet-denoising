# Single-Precision C99 Embedded Implementation

This directory provides the production single-precision C99 implementation of the adaptive block-threshold low-latency MEMS gyroscope wavelet denoiser (`include/gyro_wavelet_nbg.h` and `src/gyro_wavelet_nbg.c`), together with a minimal host replay verification program (`demo_replay.c`) and an optional `ctypes` batch bridge (`host_bridge.c`).

## Production Files

- `include/gyro_wavelet_nbg.h` — Public API and context structs (`gyro_wavelet_ctx`: 2316 bytes; `gyro_wavelet3_ctx`: 6948 bytes = 6.79 KiB).
- `src/gyro_wavelet_nbg.c` — Self-contained C99 implementation requiring only standard `<stdint.h>`, `<stddef.h>`, and `<math.h>` (with `expf` invoked only during one-time initialization; steady-state execution uses only elementary floating-point arithmetic and comparisons).

## Cold-Start Schedule

Sample arrival indexing starts at $n = 0$ (internal `ctx->n` is initialized to `-1` and incremented on each accepted finite sample):

- **$n = 0\text{--}11$**: Left-boundary approximation states are padded with the initial sample $x(0)$ (`ctx->left[0..4]`), uncomputed historical detail coefficients return `0.0f`, and `gyro_wavelet_step` outputs `y = 0.0f`, `valid = 0`.
- **$n = 12$**: First valid 12-sample fixed-delay output $\hat{\omega}(n-12)$ (`valid = 1`).
- **$n = 0\text{--}48$**: Level-1 boundary magnitudes $\sqrt{\gamma_0}|d_{1,n}(n)|$ are buffered into `ctx->cold[0..48]`; all variance states remain at `1.0f` and dual gating is disabled with $\mu(n) = 1.0$.
- **$n = 49$**: `ctx->cold[0..49]` is insertion-sorted to compute the median $\xi_{\mathrm{med}}$ and $q_{\mathrm{cold}} = \max((\xi_{\mathrm{med}}/0.67448975)^2, 10^{-18})$, initializing $q_1\text{--}q_4$ and $q_{\mathrm{slow}}$ to $q_{\mathrm{cold}}$, setting $\bar{r}_{1\text{--}3} = 0.5$, and enabling dual gating.
- **$n \ge 50$**: Recursive Tukey biweight-based noise-variance estimation updates $q_1\text{--}q_3$, updates $q_{\mathrm{slow}}$, and clamps $q_4 \in [0.5 q_{\mathrm{slow}}, 1.8 q_{\mathrm{slow}}]$.
- **$n = 80$**: The 32-sample normalized detail energy ring buffers (`ctx->nb_ring[3][32]`) complete full turnover of post-$n=49$ entries, concluding the cold-start transition.

## Build and Verification

Compile and run the host demo with GCC (strict IEEE-754 binary32 rounding, no FMA contraction):

```bash
gcc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
    -Iinclude src/gyro_wavelet_nbg.c demo_replay.c -o demo_replay -lm
./demo_replay
```

Or using `make`:

```bash
make all
./demo_replay
```

To verify 0-ULP bit-exact parity between host single-precision replay and the STM32U575 online acquisition packets:

```bash
./demo_replay ../turntable_experiments/data/condition5_intermittent_burst/raw.bin
```

## STM32U575 Firmware Compiler Flags

For Cortex-M33 hard-float deployment matching the paper's 0-ULP and timing evaluation:

```text
-std=c99 -O3 -Wall -Wextra -Werror -Wdouble-promotion -Wfloat-conversion \
-ffp-contract=off -fno-fast-math \
-mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard
```

Compile-time variant specialization is supported via `-DGW_COMPILED_VARIANT=1` (proposed `GW_BASE_TUKEY_NBG`) or `-DGW_COMPILED_VARIANT=0` (ungated `GW_BASE_TUKEY`).
