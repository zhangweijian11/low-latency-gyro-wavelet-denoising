#include "gyro_wavelet_nbg.h"
#include <math.h>

#if GW_COMPILED_VARIANT < -1 || GW_COMPILED_VARIANT > 2
#error Invalid GW_COMPILED_VARIANT
#endif
#if defined(GW_STEP_ONLY) && defined(GW_INIT_ONLY)
#error Select only one compilation scope
#endif
#ifdef GW_EXPECT_CTX_SIZE
typedef char gw_check_ctx_size[(sizeof(gyro_wavelet_ctx) == GW_EXPECT_CTX_SIZE) ? 1 : -1];
#endif

#ifndef GW_INIT_ONLY
/* Float32 bit-exact tables generated from the protected JS objects. */
static const float gw_ct[3][6] = {
    {0x1.c48c60p-2f, -0x1.f1cd9cp-1f, 0x1.6a09e6p-2f, 0x1.6a09e6p-2f, -0x1.6a09e6p-4f, -0x1.6a09e6p-4f},
    {-0x1.e2b7dep-3f, 0x1.4bde68p-1f, -0x1.0f876cp-1f, 0x1.e2b7dep-5f, 0x1.e2b7dep-5f, 0.0f},
    {-0x1.6a09e6p-4f, -0x1.6a09e6p-4f, 0x1.6a09e6p-1f, -0x1.6a09e6p-1f, 0x1.6a09e6p-4f, 0x1.6a09e6p-4f}
};

static const uint8_t gw_ct_length[3] = {
    6, 5, 6
};

static const float gw_inv_c[3] = {
    0x1.afc19ep-1f, 0x1.24e758p+0f, 0x1.f82ec8p-1f
};

static const float gw_inv_c2[3] = {
    0x1.6c16c2p-1f, 0x1.4f2094p+0f, 0x1.f07c20p-1f
};

static const float gw_scalar[10] = {
    0x1.6a09e6p-1f, 0x1.4e5e0ap-4f, 0x1.639600p-5f,
    0x1.67ac2cp+0f, 0x1.f242e4p-2f, 0x1.86b2eap+2f,
    0x1.511490p+0f, 0x1.a89faap+2f, 0x1.9ad288p+3f,
    0x1.896eb8p+2f
};

#define gw_low (gw_scalar[0])

#define gw_tukey_inv_csq (gw_scalar[1])

#define gw_tukey_eta (gw_scalar[2])

#define gw_tukey_c (gw_scalar[3])

#define gw_spp_theta (gw_scalar[4])

#define gw_spp_a (gw_scalar[5])

#define gw_spp_c (gw_scalar[6])

#define gw_lambda_one_sq (gw_scalar[7])

#define gw_lambda_three (gw_scalar[8])

#define gw_nb_threshold (gw_scalar[9])

static const float gw_weight[99] = {
    0x1.000000p-18f, -0x1.000000p-18f, -0x1.200000p-15f, 0x1.59aaaap-9f,
    0x1.320000p-9f, 0x1.7c0000p-10f, -0x1.900000p-12f, -0x1.055556p-9f,
    -0x1.440000p-9f, -0x1.5c0000p-9f, -0x1.3c0000p-9f, 0x1.d638e4p-10f,
    0x1.9aaaaap-10f, 0x1.caaaaap-11f, -0x1.355556p-11f, -0x1.c1c71cp-10f,
    -0x1.01aaaap-9f, -0x1.fcaaaap-10f, -0x1.8caaaap-10f, -0x1.562aaap-7f,
    -0x1.310000p-7f, -0x1.8e0000p-8f, 0x1.100000p-11f, 0x1.beaaaap-8f,
    0x1.260000p-7f, 0x1.4a0000p-7f, 0x1.3a0000p-7f, -0x1.018000p-6f,
    -0x1.ca0000p-7f, -0x1.260000p-7f, 0x1.500000p-10f, 0x1.620000p-7f,
    0x1.c8a000p-7f, 0x1.f76000p-7f, 0x1.d26000p-7f, 0x1.05a9c8p-4f,
    0x1.036556p-4f, 0x1.c03556p-5f, 0x1.113556p-5f, 0x1.a5c71cp-8f,
    0x1.555556p-14f, -0x1.555556p-12f, 0x1.155556p-7f, 0x1.6a09e6p-2f,
    -0x1.6a09e6p-2f, -0x1.000000p-6f, 0x1.000000p-6f, 0x1.200000p-3f,
    0x1.c00000p-4f, -0x1.c00000p-4f, -0x1.200000p-3f, -0x1.000000p-6f,
    0x1.000000p-6f, 0x1.6a09e6p-11f, -0x1.6a09e6p-11f, -0x1.974b24p-8f,
    -0x1.3cc8aap-8f, -0x1.6a09e6p-10f, 0x1.974b24p-7f, 0x1.755a36p-5f,
    0x1.b93c10p-5f, 0x1.974b24p-5f, 0x1.c48c60p-6f, -0x1.c48c60p-6f,
    -0x1.9cf34ap-5f, -0x1.b93c10p-5f, -0x1.755a36p-5f, -0x1.974b24p-7f,
    0x1.6a09e6p-10f, 0x1.3cc8aap-8f, 0x1.974b24p-8f, 0x1.6a09e6p-11f,
    -0x1.000000p-15f, 0x1.000000p-15f, 0x1.200000p-12f, 0x1.c00000p-13f,
    0x1.000000p-14f, -0x1.200000p-11f, -0x1.080000p-9f, -0x1.300000p-9f,
    -0x1.c00000p-10f, -0x1.400000p-10f, -0x1.400000p-10f, -0x1.60aaaap-6f,
    -0x1.340000p-6f, -0x1.580000p-7f, 0x1.d00000p-8f, 0x1.515556p-6f,
    0x1.7c8000p-6f, 0x1.838000p-6f, 0x1.5f8000p-6f, 0x1.5d2aaap-6f,
    0x1.330000p-6f, 0x1.6a0000p-7f, -0x1.4c0000p-8f, -0x1.2b5556p-6f,
    -0x1.600000p-6f, -0x1.700000p-6f, -0x1.500000p-6f
};

static const int8_t gw_term_offset[99] = {
    -42, -41, -40, -39, -38, -37, -36, -35, -34, -33, -32, -31,
    -30, -29, -28, -27, -26, -25, -24, -23, -22, -21, -20, -19,
    -18, -17, -16, -15, -14, -13, -12, -11, -10, -9, -8, -7,
    -6, -5, -4, -3, -2, -1, 0, -12, -11, -14, -13, -12,
    -11, -10, -9, -8, -7, -18, -17, -16, -15, -14, -13, -12,
    -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0,
    -26, -25, -24, -23, -22, -21, -20, -19, -18, -17, -16, -15,
    -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3,
    -2, -1, 0
};

static const uint8_t gw_term_level[99] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4
};

static const uint16_t gw_a_offset[5] = {
    0, 8, 24, 56, 120
};

static const uint8_t gw_a_mask[5] = {
    7, 15, 31, 63, 63
};

static const uint16_t gw_d_offset[4] = {
    0, 16, 48, 80
};

static const uint8_t gw_d_mask[4] = {
    15, 31, 31, 31
};

static float gw_max(float a, float b) { return a > b ? a : b; }
static float gw_min(float a, float b) { return a < b ? a : b; }

static float gw_a(const gyro_wavelet_ctx *c, unsigned j, int32_t t)
{
    if (t < 0) return c->left[j];
    return c->a[gw_a_offset[j] + ((uint32_t)t & gw_a_mask[j])];
}

static float gw_d(const gyro_wavelet_ctx *c, unsigned j, int32_t t)
{
    const unsigned i = gw_d_offset[j - 1U] + ((uint32_t)t & gw_d_mask[j - 1U]);
    if (t < 0 && c->d_tag[i] != t) return 0.0f;
    return c->d[i];
}

static void gw_analysis(gyro_wavelet_ctx *c, float x)
{
    unsigned j, p, k;
    const int32_t n = c->n;
    if (n == 0) c->left[0] = x;
    c->a[(uint32_t)n & gw_a_mask[0]] = x;
    for (j = 1U; j <= 4U; ++j) {
        const int32_t stride = (int32_t)(1U << (j - 1U));
        const float u = gw_low * gw_a(c, j - 1U, n);
        const float v = gw_low * gw_a(c, j - 1U, n - stride);
        const float a = u + v;
        c->a[gw_a_offset[j] + ((uint32_t)n & gw_a_mask[j])] = a;
        if (n == 0) c->left[j] = a;
        for (p = 0U; p < 3U; ++p) {
            float total = 0.0f;
            const int32_t t = n - (int32_t)p * stride;
            const unsigned index = gw_d_offset[j - 1U] + ((uint32_t)t & gw_d_mask[j - 1U]);
            for (k = 0U; k < gw_ct_length[p]; ++k) {
                const float product = gw_ct[p][k] * gw_a(c, j - 1U, n - (int32_t)k * stride);
                total = total + product;
            }
            c->d[index] = total;
            c->d_tag[index] = t;
        }
    }
}

static float gw_energy(const gyro_wavelet_ctx *c, unsigned j, int32_t t)
{
    unsigned state = (unsigned)(c->n - t) >> (j - 1U);
    const float d = gw_d(c, j, t);
    const float square = d * d;
    if (state > 2U) state = 2U;
    return square * gw_inv_c2[state];
}

static void gw_cold(gyro_wavelet_ctx *c)
{
    int i, k;
    const unsigned index = (unsigned)c->n;
    const float z = gw_d(c, 1U, c->n) * gw_inv_c[0];
    if (index >= 50U) return;
    c->cold[index] = fabsf(z);
    if (c->n != 49) return;
    for (i = 1; i < 50; ++i) {
        const float v = c->cold[i];
        k = i - 1;
        while (k >= 0 && c->cold[k] > v) {
            c->cold[k + 1] = c->cold[k];
            --k;
        }
        c->cold[k + 1] = v;
    }
    {
        const float sum = c->cold[24] + c->cold[25];
        const float median = 0.5f * sum;
        const float sd = median / 0.67448975f;
        const float variance = gw_max(sd * sd, 1.0e-18f);
        for (i = 0; i < 4; ++i) c->noise[i] = variance;
        for (i = 0; i < 3; ++i) c->rejection_bar[i] = 0.5f;
        c->slow = variance;
    }
}

#if GW_COMPILED_VARIANT != 2
static void gw_tukey(gyro_wavelet_ctx *c)
{
    unsigned j;
    for (j = 0U; j < 3U; ++j) {
        const float old = c->noise[j];
        const float z = gw_d(c, j + 1U, c->n) * gw_inv_c[0];
        const float energy = z * z;
        const float u = energy / gw_max(old, 1.0e-18f);
        const float a = gw_max(0.0f, 1.0f - u * gw_tukey_inv_csq);
        float w = a * a;
        const float rejection = 1.0f - w;
        const float bar = c->alpha_stag * c->rejection_bar[j] + (1.0f - c->alpha_stag) * rejection;
        if (bar > 0.99f) w = gw_max(w, 0.01f);
        c->rejection_bar[j] = bar;
        c->noise[j] = gw_max(old + (gw_tukey_eta * w) * (gw_tukey_c * energy - old), 1.0e-18f);
    }
}
#endif

#if GW_COMPILED_VARIANT == -1 || GW_COMPILED_VARIANT == 2
static void gw_spp(gyro_wavelet_ctx *c)
{
    unsigned j;
    for (j = 0U; j < 3U; ++j) {
        const float old = c->noise[j];
        const float energy = gw_energy(c, j + 1U, c->n);
        const float ratio = energy / gw_max(old, 1.0e-18f);
        const float exponent = gw_min(80.0f, gw_max(0.0f, gw_spp_theta * ratio));
        const float odds = gw_spp_a * expf(-exponent);
        const float den = 1.0f + odds;
        float h0 = odds / den;
        float h1 = 1.0f / den;
        const float bar = c->alpha_stag * c->rejection_bar[j] + (1.0f - c->alpha_stag) * h1;
        float innovation, r;
        if (bar > 0.99f) {
            h1 = gw_min(h1, 0.99f);
            h0 = gw_max(h0, 0.01f);
        }
        c->rejection_bar[j] = bar;
        innovation = (h0 * gw_spp_c) * energy;
        r = innovation + h1 * old;
        c->noise[j] = c->alpha_pow * old + (1.0f - c->alpha_pow) * r;
    }
}
#endif

#if GW_COMPILED_VARIANT == -1 || GW_COMPILED_VARIANT == 1
static void gw_nb(gyro_wavelet_ctx *c)
{
    unsigned i, k;
    const unsigned slot = (uint32_t)c->n & 31U;
    for (i = 0U; i < 3U; ++i) {
        const float d = gw_d(c, i + 2U, c->n);
        const float square = d * d;
        const float denominator = 1.40625f * c->noise[i + 1U];
        float sum = 0.0f;
        c->nb_ring[i][slot] = square / denominator;
        for (k = 0U; k < 32U; ++k) sum = sum + c->nb_ring[i][k];
        c->nb_mean[i] = sum * 0.03125f;
    }
    if (c->n < 49) { c->mu = 1.0f; return; }
    {
        const float fine = c->nb_mean[0] + c->nb_mean[1];
        const float rho = c->nb_mean[2] / (fine + 1.0e-12f);
        const float a = gw_min(1.0f, gw_max(0.0f, (fine - gw_nb_threshold) * 0.1f));
        const float b = gw_min(1.0f, gw_max(0.0f, (0.4f - rho) * 4.0f));
        c->mu = 1.0f + (2.0f * a) * b;
    }
}
#endif

static float gw_shrink(const gyro_wavelet_ctx *c, unsigned j, int32_t t)
{
    const int32_t stride = (int32_t)(1U << j);
    const float d = gw_d(c, j, t);
    float q = 0.0f;
    float threshold = gw_lambda_one_sq;
    float gain;
    if (j <= 3U && t + stride <= c->n) {
        int k;
        threshold = gw_lambda_three;
        for (k = -1; k <= 1; ++k) q = q + gw_energy(c, j, t + k * stride);
    } else q = gw_energy(c, j, t);
    if (j == 2U || j == 3U) threshold = threshold * c->mu;
    gain = gw_max(0.0f, 1.0f - (threshold * c->noise[j - 1U]) / (q + 1.0e-18f));
    return gain * d;
}

void gyro_wavelet_step(gyro_wavelet_ctx *c, float x, float *y, uint8_t *valid)
{
    unsigned i;
    float a = 0.0f, d = 0.0f;
    if (y == NULL || valid == NULL) return;
    *y = 0.0f; *valid = 0U;
    if (c == NULL || !c->initialized || !isfinite(x)) return;
    if (c->n >= 1073741824) {
        for (i = 0U; i < 112U; ++i)
            if (c->d_tag[i] != INT32_MIN) c->d_tag[i] -= 536870912;
        c->n -= 536870912;
    }
    ++c->n;
    gw_analysis(c, x);
    if (c->n < 50) gw_cold(c);
    else {
#if GW_COMPILED_VARIANT == 2
        gw_spp(c);
#elif GW_COMPILED_VARIANT == 0 || GW_COMPILED_VARIANT == 1
        gw_tukey(c);
#else
        if (c->variant == (uint8_t)GW_O0_SPP) gw_spp(c); else gw_tukey(c);
#endif
        c->slow = c->alpha_slow * c->slow + (1.0f - c->alpha_slow) * c->noise[0];
        c->noise[3] = gw_min(1.8f * c->slow, gw_max(0.5f * c->slow, c->noise[0]));
    }
    c->mu = 1.0f;
#if GW_COMPILED_VARIANT == 1
    gw_nb(c);
#elif GW_COMPILED_VARIANT == -1
    if (c->variant == (uint8_t)GW_BASE_TUKEY_NBG) gw_nb(c);
#endif
    if (c->n < 12) { c->approximation = 0.0f; c->details = 0.0f; return; }
    for (i = 0U; i < 99U; ++i) {
        const int32_t t = c->n + gw_term_offset[i];
        const unsigned j = gw_term_level[i];
        if (j == 0U) a = a + gw_weight[i] * gw_a(c, 4U, t);
        else d = d + gw_weight[i] * gw_shrink(c, j, t);
    }
    c->approximation = a; c->details = d;
    *y = a + d; *valid = 1U;
}

void gyro_wavelet3_step(gyro_wavelet3_ctx *c, const float x[3], float y[3], uint8_t *valid)
{
    unsigned i;
    uint8_t flag;
    float input[3];
    if (y == NULL || valid == NULL) return;
    if (x != NULL) for (i = 0U; i < 3U; ++i) input[i] = x[i];
    *valid = 0U;
    for (i = 0U; i < 3U; ++i) y[i] = 0.0f;
    if (c == NULL || x == NULL) return;
    for (i = 0U; i < 3U; ++i)
        if (!c->axis[i].initialized || !isfinite(input[i])) return;
    *valid = 1U;
    for (i = 0U; i < 3U; ++i) {
        gyro_wavelet_step(&c->axis[i], input[i], &y[i], &flag);
        if (!flag) *valid = 0U;
    }
}

size_t gyro_wavelet_readonly_bytes(void)
{
    return sizeof(gw_ct) + sizeof(gw_ct_length) + sizeof(gw_inv_c) + sizeof(gw_inv_c2)
        + sizeof(gw_weight) + sizeof(gw_term_offset) + sizeof(gw_term_level)
        + sizeof(gw_a_offset) + sizeof(gw_a_mask) + sizeof(gw_d_offset) + sizeof(gw_d_mask)
        + sizeof(gw_scalar);
}
#endif

#ifndef GW_STEP_ONLY
int gyro_wavelet_init_variant(gyro_wavelet_ctx *c, float fs, gyro_wavelet_variant variant)
{
    unsigned i, j;
    if (c == NULL) return 0;
    c->initialized = 0U;
    if (!isfinite(fs) || fs <= 0.0f || (unsigned)variant > (unsigned)GW_O0_SPP) return 0;
#if GW_COMPILED_VARIANT != -1
    if ((int)variant != GW_COMPILED_VARIANT) return 0;
#endif
    for (i = 0U; i < 184U; ++i) c->a[i] = 0.0f;
    for (i = 0U; i < 112U; ++i) { c->d[i] = 0.0f; c->d_tag[i] = INT32_MIN; }
    for (i = 0U; i < 5U; ++i) c->left[i] = 0.0f;
    for (i = 0U; i < 4U; ++i) c->noise[i] = 1.0f;
    for (i = 0U; i < 3U; ++i) {
        c->rejection_bar[i] = 0.5f; c->nb_mean[i] = 0.0f;
        for (j = 0U; j < 32U; ++j) c->nb_ring[i][j] = 0.0f;
    }
    for (i = 0U; i < 50U; ++i) c->cold[i] = 0.0f;
    c->slow = 1.0f; c->mu = 1.0f;
    c->alpha_stag = expf(-1.0f / (fs * 0.15186f));
    c->alpha_slow = expf(-1.0f / fs);
    c->alpha_pow = variant == GW_O0_SPP ? expf(-1.0f / (fs * 0.07170f)) : 0.0f;
    c->fs_hz = fs; c->approximation = 0.0f; c->details = 0.0f;
    c->n = -1; c->variant = (uint8_t)variant; c->initialized = 1U;
    return 1;
}

int gyro_wavelet_init(gyro_wavelet_ctx *c, float fs)
{
#if GW_COMPILED_VARIANT != -1
    return gyro_wavelet_init_variant(c, fs, (gyro_wavelet_variant)GW_COMPILED_VARIANT);
#else
    return gyro_wavelet_init_variant(c, fs, GW_BASE_TUKEY_NBG);
#endif
}

int gyro_wavelet3_init_variant(gyro_wavelet3_ctx *c, float fs, gyro_wavelet_variant variant)
{
    unsigned i;
    if (c == NULL) return 0;
    for (i = 0U; i < 3U; ++i) c->axis[i].initialized = 0U;
    for (i = 0U; i < 3U; ++i) if (!gyro_wavelet_init_variant(&c->axis[i], fs, variant)) return 0;
    return 1;
}

int gyro_wavelet3_init(gyro_wavelet3_ctx *c, float fs)
{
#if GW_COMPILED_VARIANT != -1
    return gyro_wavelet3_init_variant(c, fs, (gyro_wavelet_variant)GW_COMPILED_VARIANT);
#else
    return gyro_wavelet3_init_variant(c, fs, GW_BASE_TUKEY_NBG);
#endif
}
#endif
