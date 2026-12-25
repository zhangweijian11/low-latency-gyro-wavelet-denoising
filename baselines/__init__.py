"""Comparison baselines and common 12-sample delay alignment utilities."""
from .alignment import DELAY, fifo_delay, replay_c99_1d, replay_c99_3d, target_align
from .atw import atw12_replay
from .fir_lowpass import fir25_lowpass, fir25_taps
from .kalman_filter import kalman_filter_c99, kalman_filter_py
from .sliding_mad_wavelet import sliding_mad_wavelet_replay
from .swt_exp_threshold import swt_exp_replay

__all__ = [
    "DELAY",
    "fifo_delay",
    "target_align",
    "replay_c99_1d",
    "replay_c99_3d",
    "fir25_lowpass",
    "fir25_taps",
    "kalman_filter_py",
    "kalman_filter_c99",
    "atw12_replay",
    "swt_exp_replay",
    "sliding_mad_wavelet_replay",
]
