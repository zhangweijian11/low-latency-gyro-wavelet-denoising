import numpy as np
import pywt

WAVELET = pywt.Wavelet("db4")
LEVEL = 7
M = (2**LEVEL - 1) * (WAVELET.dec_len - 1)
MODES = ("symmetric", "reflect", "periodization")


def pad_width(n, padding):
    if padding not in ("A", "B", "C"):
        raise ValueError(f"Unknown padding: {padding}")
    half, odd = divmod(n, 2)
    return half + odd * (padding == "C"), half + odd * (padding == "B")


def pad_window(x, padding="A"):
    x = np.asarray(x, dtype=float)
    widths = [(0, 0)] * (x.ndim - 1) + [pad_width(x.shape[-1], padding)]
    return np.pad(x, widths, mode="symmetric")


def decompose(x, padding="A", mode="symmetric"):
    return pywt.wavedec(pad_window(x, padding), WAVELET, level=LEVEL, mode=mode)


def reconstruct(coeffs, padding="A", mode="symmetric", n=M):
    left, right = pad_width(n, padding)
    y = pywt.waverec(coeffs, WAVELET, mode=mode)
    if y.shape[-1] not in (left + n + right, left + n + right + 1):
        raise RuntimeError("Unexpected IDWT length")
    return y[..., left:left+n]


def calibration_details(x, mode="symmetric"):
    return pywt.dwt(x, WAVELET, mode=mode)[1]


def observed_variances(coeffs, convention):
    details = coeffs[:0:-1]  # D1,...,D7
    with np.errstate(over="ignore", invalid="ignore"):
        if convention == "zero_mean":
            values = [np.mean(d**2, axis=-1) for d in details]
        elif convention in ("ddof0", "ddof1"):
            values = [np.var(d, axis=-1, ddof=int(convention[-1])) for d in details]
        else:
            raise ValueError(f"Unknown variance convention: {convention}")
    obs = np.stack(values, axis=-1)
    if not np.isfinite(obs).all():
        raise ValueError("Observed detail variance outside float64 range")
    return obs
