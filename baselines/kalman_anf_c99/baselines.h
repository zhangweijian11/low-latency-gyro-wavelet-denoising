#ifndef THEORY_BASELINES_H
#define THEORY_BASELINES_H

typedef struct {
    float a, base, x1, x2, y1, y2;
    float previous, hp, u1, u2, e1, e2, v1, v2;
    int initialized;
} TheoryANF;

typedef struct {
    float omega, acceleration, p00, p01, p11;
    float dt, q00, q01, q11;
    int initialized;
} TheoryKF;

void theory_anf_init(TheoryANF *s);
float theory_anf_step(TheoryANF *s, float x);
void theory_kf_init(TheoryKF *s, float fs);
float theory_kf_step(TheoryKF *s, float x);
/* mode 0: ANF; mode 1: KF. Output age is zero samples. */
int theory_baseline_replay(const float *x, int n, float fs, int mode, float *y);

#endif
