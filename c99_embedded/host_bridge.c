/*
 * Optional C99 shared-library bridge exposing batch replay of the unmodified
 * gyro_wavelet_nbg.c production kernel for Python simulation and turntable
 * evaluation scripts via ctypes.
 */
#include "gyro_wavelet_nbg.h"

#include <stdint.h>

#if defined(_WIN32)
#define GW_EXPORT __declspec(dllexport)
#else
#define GW_EXPORT
#endif

static uint16_t encode_q12(float m)
{
    int32_t q;
    if (m < 0.0f) m = 0.0f;
    q = (int32_t)(m * 4096.0f + 0.5f);
    if (q > 65535) q = 65535;
    return (uint16_t)q;
}

GW_EXPORT int gw_replay_1d(const float *x, int n, float fs_hz, int variant,
                           float *y, float *noise_out, float *mu_out,
                           float *approx_out, uint8_t *valid_out)
{
    gyro_wavelet_ctx ctx;
    int i, j;
    if (n < 0 || (n > 0 && (x == NULL || y == NULL))) return -1;
    if (!gyro_wavelet_init_variant(&ctx, fs_hz, (gyro_wavelet_variant)variant)) return -2;
    for (i = 0; i < n; ++i) {
        uint8_t v = 0U;
        gyro_wavelet_step(&ctx, x[i], &y[i], &v);
        if (valid_out != NULL) valid_out[i] = v;
        if (mu_out != NULL) mu_out[i] = ctx.mu;
        if (approx_out != NULL) approx_out[i] = ctx.approximation;
        if (noise_out != NULL) {
            for (j = 0; j < 4; ++j) noise_out[i * 4 + j] = ctx.noise[j];
        }
    }
    return 0;
}

GW_EXPORT int gw_replay_3d(const float *x, int n, float fs_hz, int variant,
                           float *y, float *mu_out, uint16_t *mu_q12_out,
                           uint8_t *valid_out)
{
    gyro_wavelet3_ctx ctx;
    int i, ax;
    if (n < 0 || (n > 0 && (x == NULL || y == NULL))) return -1;
    if (!gyro_wavelet3_init_variant(&ctx, fs_hz, (gyro_wavelet_variant)variant)) return -2;
    for (i = 0; i < n; ++i) {
        uint8_t v = 0U;
        float m = 0.0f;
        gyro_wavelet3_step(&ctx, x + i * 3, y + i * 3, &v);
        if (valid_out != NULL) valid_out[i] = v;
        for (ax = 0; ax < 3; ++ax) {
            float mu_ax = ctx.axis[ax].mu;
            if (mu_out != NULL) mu_out[i * 3 + ax] = mu_ax;
            if (mu_ax > m) m = mu_ax;
        }
        if (mu_q12_out != NULL) mu_q12_out[i] = encode_q12(m);
    }
    return 0;
}
