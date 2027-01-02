"""Signal preprocessing: resampling and band-pass filtering.

Paper section: Methods, Preprocessing.

- Resampling uses polyphase filtering (scipy.signal.resample_poly [virtanen2020]),
  so every database shares the MIT-BIH time base of 360 Hz [moody2001].
- Filtering is a Butterworth band-pass [butterworth1930] applied forwards and
  backwards (zero phase), so the R peak does not move. 0.5 Hz removes baseline
  wander and 40 Hz removes mains and muscle noise, as in v0.
"""
from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .config import BANDPASS, FILTER_ORDER, FS


def resample(signal, fs, target=FS):
    """Resample a 1-D signal from `fs` to `target` Hz."""
    if float(fs).is_integer():
        ratio = Fraction(int(target), int(fs))
    else:
        ratio = Fraction(target / fs).limit_denominator(1000)
    if ratio == 1:
        return np.asarray(signal, dtype=float)
    return resample_poly(signal, ratio.numerator, ratio.denominator)


def bandpass(signal, fs=FS, band=BANDPASS, order=FILTER_ORDER):
    """Zero-phase Butterworth band-pass filter [butterworth1930]."""
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signal)


def preprocess(signal, fs):
    """Raw single-lead ECG (any rate, mV) -> filtered signal at FS Hz.

    Missing samples (NaN) are set to 0 before filtering.
    """
    signal = np.nan_to_num(np.asarray(signal, dtype=float))
    return bandpass(resample(signal, fs))
