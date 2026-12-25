import numpy as np

CHI = 100.0


def band_fraction(level, choice):
    factors = {"low": .5, "high": 1., "arithmetic": .75, "geometric": 2**(-.5)}
    return factors[choice] * 2.**(-level)


def _map_log(alpha, beta, b):
    if not (np.isfinite(alpha) and alpha > 0 and np.isfinite(beta) and beta > 1):
        raise ValueError("MAP requires alpha > 0 and beta > 1 (finite)")
    b = np.asarray(b, dtype=float)
    if np.any((b < 0) | ~np.isfinite(b)):
        raise ValueError("Invalid Laplace scale b")
    # Equivalent to (beta*log(alpha)-log(beta*b))/(beta-1).
    with np.errstate(divide="ignore", over="ignore"):
        return np.log(alpha) + (np.log(alpha) - np.log(b) - np.log(beta))/(beta - 1)


def _exp(log_value):
    with np.errstate(over="ignore", under="ignore"):
        return np.exp(log_value)


def map_threshold(alpha, beta, b):
    return _exp(_map_log(alpha, beta, b))


def adaptive_threshold(observed, alpha, beta, noise_var, fraction, nonpositive="zero"):
    observed = np.asarray(observed, dtype=float)
    fraction = np.asarray(fraction, dtype=float)
    if not (np.isfinite(noise_var) and noise_var > 0):
        raise ValueError("Noise variance must be finite and positive")
    if not np.all(np.isfinite(observed) & (observed >= 0)):
        raise ValueError("Observed variance must be finite and nonnegative")
    if not np.all(np.isfinite(fraction) & (fraction > 0) & (fraction <= .5)):
        raise ValueError("Invalid detail frequency fraction")
    with np.errstate(over="ignore", divide="ignore", under="ignore"):
        k = observed / noise_var
        # Log-domain ratio remains useful even when a representable K is lost.
        log_exponent = np.log(CHI * fraction) + np.log(noise_var) - np.log(observed)
        r = -np.expm1(-np.exp(log_exponent))
        log_r = np.where(r > 0, np.log(r), log_exponent)
    v_signal = observed - noise_var
    if nonpositive == "zero":
        used = np.maximum(v_signal, 0)
    elif nonpositive == "floor":
        used = np.where(v_signal <= 0, .01 * noise_var, v_signal)
    else:
        raise ValueError(f"Unknown nonpositive policy: {nonpositive}")
    b = np.sqrt(used) / np.sqrt(2)
    log_t = _map_log(alpha, beta, b)
    t, eff = _exp(log_t), _exp(log_t + log_r)
    return {"observed": observed, "K": k, "b": b, "R": r, "T": t, "T_eff": eff,
            "nonpositive": v_signal <= 0,
            "overflow": ~np.isfinite(k) | (np.isinf(t) & (b > 0)) | (np.isinf(eff) & (b > 0)),
            "underflow": (r == 0) | (t == 0) | (eff == 0) | ((k == 0) & (observed > 0))}


def soft(x, threshold):
    x = np.asarray(x)
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)
