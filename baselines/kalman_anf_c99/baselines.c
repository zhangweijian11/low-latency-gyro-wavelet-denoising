#include "baselines.h"

#ifdef _WIN32
/* MSVC ABI marker; no CRT startup or runtime allocation is needed. */
int _fltused = 0;
#endif

#define ANF_R 0.98f
#define ANF_R2 0.9604f
#define ANF_MU 0.0001f
#define ANF_A0 (-1.457937254842823f)
#define ANF_AMIN (-1.984229402628956f)
#define ANF_AMAX 1.175570504584946f
#define NOISE_SIGMA 0.0015535731393883717f
#define NOISE_R (NOISE_SIGMA * NOISE_SIGMA)
#define KF_RATIO 0.0001f

static int finite_float(float x)
{
    return x <= 3.402823466e38f && x >= -3.402823466e38f;
}

void theory_anf_init(TheoryANF *s)
{
    s->a = ANF_A0;
    s->base = 0.0f;
    s->x1 = 0.0f; s->x2 = 0.0f;
    s->y1 = 0.0f; s->y2 = 0.0f;
    s->previous = 0.0f; s->hp = 0.0f;
    s->u1 = 0.0f; s->u2 = 0.0f;
    s->e1 = 0.0f; s->e2 = 0.0f;
    s->v1 = 0.0f; s->v2 = 0.0f;
    s->initialized = 0;
}

float theory_anf_step(TheoryANF *s, float x)
{
    float residual, y, gain, u, e, v, next_a;
    if (!s->initialized) {
        s->base = x; s->previous = x; s->initialized = 1;
        return x;
    }
    residual = x - s->base;
    y = residual + s->a * s->x1 + s->x2
        - ANF_R * s->a * s->y1 - ANF_R2 * s->y2;
    gain = (1.0f + ANF_R * s->a + ANF_R2) / (2.0f + s->a);

    /* Only the adaptation detector rejects DC; output remains a notch. */
    u = x - s->previous + 0.995f * s->hp;
    e = u + s->a * s->u1 + s->u2
        - ANF_R * s->a * s->e1 - ANF_R2 * s->e2;
    v = s->u1 - ANF_R * s->e1
        - ANF_R * s->a * s->v1 - ANF_R2 * s->v2;
    /* Normalized prediction-error gradient, bounded by mu/2 per sample. */
    next_a = s->a - ANF_MU * (e * v) / (NOISE_R + e * e + v * v);
    if (next_a < ANF_AMIN) next_a = ANF_AMIN;
    if (next_a > ANF_AMAX) next_a = ANF_AMAX;
    s->x2 = s->x1; s->x1 = residual;
    s->y2 = s->y1; s->y1 = y;
    s->u2 = s->u1; s->u1 = u;
    s->e2 = s->e1; s->e1 = e;
    s->v2 = s->v1; s->v1 = v;
    s->previous = x; s->hp = u; s->a = next_a;
    return s->base + gain * y;
}

void theory_kf_init(TheoryKF *s, float fs)
{
    float q;
    s->dt = 1.0f / fs;
    q = KF_RATIO * NOISE_R / (s->dt * s->dt * s->dt);
    s->q00 = q * s->dt * s->dt * s->dt / 3.0f;
    s->q01 = q * s->dt * s->dt / 2.0f;
    s->q11 = q * s->dt;
    s->omega = 0.0f; s->acceleration = 0.0f;
    s->p00 = NOISE_R; s->p01 = 0.0f;
    s->p11 = NOISE_R / (s->dt * s->dt);
    s->initialized = 0;
}

float theory_kf_step(TheoryKF *s, float x)
{
    float a, b, c, k0, k1, innovation, l;
    if (!s->initialized) {
        s->omega = x; s->initialized = 1;
        return x;
    }
    s->omega += s->dt * s->acceleration;
    a = s->p00 + 2.0f * s->dt * s->p01
        + s->dt * s->dt * s->p11 + s->q00;
    b = s->p01 + s->dt * s->p11 + s->q01;
    c = s->p11 + s->q11;
    k0 = a / (a + NOISE_R); k1 = b / (a + NOISE_R);
    innovation = x - s->omega;
    s->omega += k0 * innovation;
    s->acceleration += k1 * innovation;
    /* Joseph form maintains covariance positivity in binary32. */
    l = 1.0f - k0;
    s->p00 = l * l * a + k0 * k0 * NOISE_R;
    s->p01 = l * (b - k1 * a) + k0 * k1 * NOISE_R;
    s->p11 = c - 2.0f * k1 * b + k1 * k1 * a + k1 * k1 * NOISE_R;
    return s->omega;
}

int theory_baseline_replay(const float *x, int n, float fs, int mode, float *y)
{
    TheoryANF anf;
    TheoryKF kf;
    int i;
    if (n < 0 || !finite_float(fs) || fs < 1.0f || fs > 1000000.0f
        || (mode != 0 && mode != 1) || (n && (!x || !y))) return -1;
    theory_anf_init(&anf);
    theory_kf_init(&kf, fs);
    for (i = 0; i < n; ++i) {
        if (!finite_float(x[i])) return -2;
        y[i] = mode == 0 ? theory_anf_step(&anf, x[i]) : theory_kf_step(&kf, x[i]);
        if (!finite_float(y[i])) return -3;
    }
    return 0;
}
