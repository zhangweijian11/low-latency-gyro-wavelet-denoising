from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln


def ggd_variance(alpha, beta):
    if not (np.isfinite(alpha) and alpha > 0 and np.isfinite(beta) and beta > 0):
        raise ValueError("GGD requires finite positive alpha and beta")
    with np.errstate(over="ignore", under="ignore"):
        variance = np.exp(2 * np.log(alpha) + gammaln(3 / beta) - gammaln(1 / beta))
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("GGD variance outside float64 range")
    return float(variance)


def sample_ggd(rng, size, alpha, beta):
    ggd_variance(alpha, beta)
    # (|Z|/alpha)**beta follows Gamma(1/beta, 1).
    return alpha * rng.gamma(1 / beta, size=size)**(1 / beta) * rng.choice([-1, 1], size)


@dataclass(frozen=True)
class NoiseFit:
    alpha: float
    beta: float
    variance: float
    mean: float
    m1_abs: float
    m4: float
    kurtosis: float
    moments: str
    coefficient_count: int
    root_status: str = "converged"


def estimate_ggd(details, moments="m24"):
    z = np.asarray(details, dtype=float)
    if z.ndim != 1 or z.size < 4 or not np.isfinite(z).all():
        raise ValueError("Need at least four finite noise coefficients")
    scale = float(np.max(np.abs(z)))
    if scale == 0:
        raise ValueError("Zero calibration variance")
    u = z / scale
    m1, m2, m4 = np.mean(np.abs(u)), np.mean(u**2), np.mean(u**4)
    kurtosis = m4 / m2**2
    if moments == "m24":
        target = np.log(kurtosis)

        def residual(beta):
            return gammaln(5 / beta) + gammaln(1 / beta) - 2 * gammaln(3 / beta) - target
    elif moments == "m12":
        target = np.log(m1**2 / m2)

        def residual(beta):
            return 2 * gammaln(2 / beta) - gammaln(1 / beta) - gammaln(3 / beta) - target
    else:
        raise ValueError(f"Unknown moment set: {moments}")
    lo, hi = .15, 100.
    if residual(lo) * residual(hi) > 0:
        raise ValueError(f"GGD {moments} moment ratio outside beta bracket [{lo}, {hi}]")
    beta = brentq(residual, lo, hi, xtol=1e-10)
    log_v = 2 * np.log(scale) + np.log(m2)
    with np.errstate(over="ignore", under="ignore"):
        variance = np.exp(log_v)
        alpha = np.exp(.5 * (log_v + gammaln(1 / beta) - gammaln(3 / beta)))
        fourth = np.exp(4 * np.log(scale) + np.log(m4))
    if not np.isfinite([variance, alpha, fourth]).all() or min(variance, alpha) <= 0:
        raise ValueError("Calibration moments outside float64 range")
    return NoiseFit(float(alpha), beta, float(variance), float(np.mean(u)*scale),
                    float(m1*scale), float(fourth), float(kurtosis), moments, z.size)
