#ifndef GYRO_WAVELET_NBG_H
#define GYRO_WAVELET_NBG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Set to 0/1/2 for a specialized firmware build, or -1 for all three. */
#ifndef GW_COMPILED_VARIANT
#define GW_COMPILED_VARIANT (-1)
#endif

typedef enum {
    GW_BASE_TUKEY = 0,
    GW_BASE_TUKEY_NBG = 1,
    GW_O0_SPP = 2
} gyro_wavelet_variant;

typedef struct {
    float a[184];
    float d[112];
    int32_t d_tag[112];
    float left[5];
    float noise[4];
    float rejection_bar[3];
    float slow;
    float cold[50];
    float nb_ring[3][32];
    float nb_mean[3];
    float mu;
    float alpha_stag;
    float alpha_slow;
    float alpha_pow;
    float fs_hz;
    float approximation;
    float details;
    int32_t n;
    uint8_t variant;
    uint8_t initialized;
} gyro_wavelet_ctx;

typedef struct {
    gyro_wavelet_ctx axis[3];
} gyro_wavelet3_ctx;

/* Success=1. fs must be finite and positive. eta_T is frozen at every ODR.
 * Two common time coefficients are initialized; SPP alone also needs alpha_pow.
 * Define GW_STEP_ONLY or GW_INIT_ONLY to audit/link the two scopes separately. */
int gyro_wavelet_init(gyro_wavelet_ctx *ctx, float fs_hz);
int gyro_wavelet_init_variant(gyro_wavelet_ctx *ctx, float fs_hz,
                             gyro_wavelet_variant variant);
int gyro_wavelet3_init(gyro_wavelet3_ctx *ctx, float fs_hz);
int gyro_wavelet3_init_variant(gyro_wavelet3_ctx *ctx, float fs_hz,
                              gyro_wavelet_variant variant);

/* Arrival n estimates target n-12. First 12 arrivals return finite y=0, valid=0.
 * Nonfinite input is rejected without advancing time. Use -ffp-contract=off;
 * do not enable fast-math/reassociation. Independent contexts are reentrant.
 * The three-axis API permits x_in==y_out and rejects an invalid frame atomically. */
void gyro_wavelet_step(gyro_wavelet_ctx *ctx, float x_in,
                       float *y_out, uint8_t *valid);
void gyro_wavelet3_step(gyro_wavelet3_ctx *ctx, const float x_in[3],
                        float y_out[3], uint8_t *valid);
size_t gyro_wavelet_readonly_bytes(void);

#ifdef __cplusplus
}
#endif
#endif
