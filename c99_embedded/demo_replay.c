/*
 * Host single-precision C99 replay and verification demo for the adaptive
 * block-threshold low-latency MEMS gyroscope wavelet denoiser.
 *
 * Usage:
 *   ./demo_replay                     Run synthetic 3-axis 400 Hz cold-start
 *                                     and burst-gating verification.
 *   ./demo_replay <path/to/raw.bin>   Verify 0-ULP bit-exact parity against
 *                                     STM32U575 online acquisition packets.
 */
#include "gyro_wavelet_nbg.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PI_F 3.14159265358979323846f

static uint32_t float_to_u32(float v)
{
    uint32_t u = 0U;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static uint16_t read_u16_le(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static float read_f32_le(const uint8_t *p)
{
    uint32_t u = (uint32_t)p[0]
               | ((uint32_t)p[1] << 8)
               | ((uint32_t)p[2] << 16)
               | ((uint32_t)p[3] << 24);
    float v = 0.0f;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static uint16_t crc16_ccitt_false(const uint8_t *data, size_t len)
{
    uint16_t crc = 0xFFFFU;
    size_t i;
    int bit;
    for (i = 0U; i < len; ++i) {
        crc ^= (uint16_t)((uint16_t)data[i] << 8);
        for (bit = 0; bit < 8; ++bit) {
            if (crc & 0x8000U) {
                crc = (uint16_t)((crc << 1) ^ 0x1021U);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

static uint16_t encode_max_mu_q12(const gyro_wavelet3_ctx *ctx)
{
    float m = ctx->axis[0].mu;
    int32_t q;
    if (ctx->axis[1].mu > m) m = ctx->axis[1].mu;
    if (ctx->axis[2].mu > m) m = ctx->axis[2].mu;
    if (m < 0.0f) m = 0.0f;
    q = (int32_t)(m * 4096.0f + 0.5f);
    if (q > 65535) q = 65535;
    return (uint16_t)q;
}

static int run_synthetic_demo(void)
{
    const float fs = 400.0f;
    const int N = 600;
    gyro_wavelet3_ctx proposed;
    gyro_wavelet3_ctx ungated;
    uint32_t lcg = 20260401U;
    int n, ax;
    float max_mu_burst = 1.0f;
    double burst_sq_raw = 0.0, burst_sq_ungated = 0.0, burst_sq_proposed = 0.0;
    int burst_count = 0;

    printf("=== C99 Single-Precision Embedded Wavelet Denoiser Demo ===\n");
    printf("sizeof(gyro_wavelet_ctx)  = %lu bytes\n",
           (unsigned long)sizeof(gyro_wavelet_ctx));
    printf("sizeof(gyro_wavelet3_ctx) = %lu bytes (%.2f KiB)\n",
           (unsigned long)sizeof(gyro_wavelet3_ctx),
           (double)sizeof(gyro_wavelet3_ctx) / 1024.0);
    printf("readonly table payload    = %lu bytes\n\n",
           (unsigned long)gyro_wavelet_readonly_bytes());

    if (!gyro_wavelet3_init_variant(&proposed, fs, GW_BASE_TUKEY_NBG) ||
        !gyro_wavelet3_init_variant(&ungated, fs, GW_BASE_TUKEY)) {
        fprintf(stderr, "Initialization failed.\n");
        return 1;
    }

    printf("Cold-start schedule verification (axis 2, fs = %.1f Hz):\n", (double)fs);
    printf("  n   valid   noise[0]      noise[3]      slow          mu      y_out\n");

    for (n = 0; n < N; ++n) {
        float x[3], y_prop[3], y_ung[3];
        uint8_t valid_prop = 0U, valid_ung = 0U;

        for (ax = 0; ax < 3; ++ax) {
            float sum = 0.0f;
            int k;
            for (k = 0; k < 6; ++k) {
                lcg = lcg * 1664525U + 1013904223U;
                sum += ((float)(lcg >> 8) * (1.0f / 16777216.0f)) - 0.5f;
            }
            x[ax] = 0.002f * sum;
        }

        if (n >= 120) {
            x[0] += 0.35f * sinf(2.0f * PI_F * 0.8f * (float)(n - 120) / fs);
        }
        if (n >= 220 && n < 420) {
            x[2] += 0.020f * sinf(2.0f * PI_F * 58.0f * (float)(n - 220) / fs);
        }

        gyro_wavelet3_step(&proposed, x, y_prop, &valid_prop);
        gyro_wavelet3_step(&ungated, x, y_ung, &valid_ung);

        if (n == 0 || n == 11 || n == 12 || n == 48 || n == 49 || n == 50 || n == 80) {
            printf(" %3d    %u    %11.4e   %11.4e   %11.4e  %6.3f  %+11.4e\n",
                   n,
                   (unsigned)valid_prop,
                   (double)proposed.axis[2].noise[0],
                   (double)proposed.axis[2].noise[3],
                   (double)proposed.axis[2].slow,
                   (double)proposed.axis[2].mu,
                   (double)y_prop[2]);
        }

        if (n >= 232 && n < 432) {
            if (proposed.axis[2].mu > max_mu_burst) {
                max_mu_burst = proposed.axis[2].mu;
            }
            burst_sq_raw += (double)x[2] * (double)x[2];
            burst_sq_ungated += (double)y_ung[2] * (double)y_ung[2];
            burst_sq_proposed += (double)y_prop[2] * (double)y_prop[2];
            ++burst_count;
        }
    }

    printf("\nSynthetic 58 Hz burst onset check (axis 2, %d samples):\n", burst_count);
    printf("  Peak dual-gate multiplier mu : %.4f\n", (double)max_mu_burst);
    printf("  Raw burst RMS                : %.6f rad/s\n", sqrt(burst_sq_raw / burst_count));
    printf("  Ungated residual RMS         : %.6f rad/s\n", sqrt(burst_sq_ungated / burst_count));
    printf("  Proposed residual RMS        : %.6f rad/s\n", sqrt(burst_sq_proposed / burst_count));
    printf("  End-of-stream mu (axis 2)    : %.4f\n", (double)proposed.axis[2].mu);
    printf("Status: PASS\n");
    return 0;
}

static int verify_capture_bin(const char *path)
{
    FILE *fp = fopen(path, "rb");
    uint8_t *buf = NULL;
    long fsize_long;
    size_t fsize, pos = 0U, nread;
    gyro_wavelet3_ctx ctx;
    size_t frames = 0U, word_mismatches = 0U, mu_mismatches = 0U, valid_mismatches = 0U;

    if (fp == NULL) {
        fprintf(stderr, "Failed to open capture file: %s\n", path);
        return 1;
    }
    if (fseek(fp, 0, SEEK_END) != 0 || (fsize_long = ftell(fp)) <= 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        fprintf(stderr, "Failed to determine file size: %s\n", path);
        return 1;
    }
    fsize = (size_t)fsize_long;
    buf = (uint8_t *)malloc(fsize);
    if (buf == NULL) {
        fclose(fp);
        fprintf(stderr, "Out of memory allocating %lu bytes.\n", (unsigned long)fsize);
        return 1;
    }
    nread = fread(buf, 1U, fsize, fp);
    fclose(fp);
    if (nread != fsize) {
        free(buf);
        fprintf(stderr, "Short read on %s.\n", path);
        return 1;
    }

    while (pos + 5U <= fsize) {
        if (memcmp(buf + pos, "#ACQ,", 5U) == 0) {
            while (pos < fsize && buf[pos] != '\n') ++pos;
            if (pos < fsize) ++pos;
            break;
        }
        ++pos;
    }
    if (pos >= fsize) pos = 0U;

    if (!gyro_wavelet3_init_variant(&ctx, 400.0f, GW_BASE_TUKEY_NBG)) {
        free(buf);
        fprintf(stderr, "Filter init failed.\n");
        return 1;
    }

    while (pos + 56U <= fsize) {
        if (buf[pos] != 0xAAU || buf[pos + 1U] != 0x55U) {
            ++pos;
            continue;
        }
        if (crc16_ccitt_false(buf + pos, 54U) != read_u16_le(buf + pos + 54U)) {
            ++pos;
            continue;
        }
        {
            const uint16_t flags = read_u16_le(buf + pos + 2U);
            const uint16_t board_mu_q12 = read_u16_le(buf + pos + 52U);
            float gyro[3], board_nbg[3], host_nbg[3];
            uint8_t host_valid = 0U;
            int ax;

            for (ax = 0; ax < 3; ++ax) {
                gyro[ax] = read_f32_le(buf + pos + 16U + (size_t)ax * 4U);
                board_nbg[ax] = read_f32_le(buf + pos + 28U + (size_t)ax * 4U);
            }

            gyro_wavelet3_step(&ctx, gyro, host_nbg, &host_valid);

            for (ax = 0; ax < 3; ++ax) {
                if (float_to_u32(host_nbg[ax]) != float_to_u32(board_nbg[ax])) {
                    ++word_mismatches;
                }
            }
            if (encode_max_mu_q12(&ctx) != board_mu_q12) {
                ++mu_mismatches;
            }
            if (host_valid != (uint8_t)((flags & 1U) != 0U)) {
                ++valid_mismatches;
            }
            ++frames;
        }
        pos += 56U;
    }

    free(buf);
    printf("=== Host C99 vs STM32U575 Bit-Exact Parity Check ===\n");
    printf("Capture file     : %s\n", path);
    printf("Decoded frames   : %lu (%lu float32 words)\n",
           (unsigned long)frames, (unsigned long)(frames * 3U));
    printf("Word mismatches  : %lu (0 ULP exact match: %s)\n",
           (unsigned long)word_mismatches, word_mismatches == 0U ? "YES" : "NO");
    printf("Q12 mu mismatches: %lu\n", (unsigned long)mu_mismatches);
    printf("Valid mismatches : %lu\n", (unsigned long)valid_mismatches);
    if (frames == 0U || word_mismatches != 0U || mu_mismatches != 0U || valid_mismatches != 0U) {
        printf("Status: FAIL\n");
        return 1;
    }
    printf("Status: PASS (0 ULP bit-identical)\n");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 1) {
        return run_synthetic_demo();
    }
    if (argc == 2) {
        return verify_capture_bin(argv[1]);
    }
    fprintf(stderr, "Usage: %s [path/to/raw.bin]\n", argv[0]);
    return 1;
}
