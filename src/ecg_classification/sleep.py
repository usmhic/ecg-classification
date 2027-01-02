"""Sleep from one ECG lead: apnea minute by minute, and sleep stages.

Paper section: Methods, Sleep.

Sleep apnea

During obstructive sleep apnea breathing stops for 10 seconds or more, again and
again. Each pause slows the heart and each recovery speeds it up, so the RR
intervals swing in a slow cycle of about 30 to 90 seconds. Breathing also moves
the heart's electrical axis, so the R-peak amplitude follows the breathing
(ECG-derived respiration, EDR) and goes flat during a pause. De Chazal et al.
[dechazal2003] showed that RR and EDR features of each minute separate apnea
from normal breathing.

Each minute gets:

- RR features of the minute itself: mean, standard deviation, RMSSD, pNN50,
  and the mean relative to the recording's median (so a slow heart is not
  mistaken for apnea);
- spectral features of the 5 minutes around it: the share of RR and EDR power
  in the very-low (0.01-0.05 Hz, the apnea cycle), low (0.05-0.15 Hz) and high
  (0.15-0.4 Hz, normal breathing) bands.

A gradient-boosted tree model combines them with the features of the two
minutes before and after, and the probabilities are averaged over 7 minutes
(this work, chosen by grouped cross-validation on the learning set; de Chazal
et al. used linear discriminants). Training and testing follow the Apnea-ECG Database
[penzel2000]: 35 learning recordings and 35 test recordings of other people,
with an apnea / normal label for every minute given by experts from the
breathing signals.

Sleep stages
The nervous system changes with the sleep stage: in deep (slow-wave) sleep the
heart slows and beats very regularly with breathing; in REM sleep and when
awake the rate is higher and less regular. The same features, on 30-second
epochs, separate awake, non-REM and REM sleep to a useful but limited degree.
They are tested on the MIT-BIH Polysomnographic Database [ichimaru1999], whose
sleep stages were scored from the EEG, one recording left out at a time
(16 people). HRV-based staging is an old idea; this simple version is this work.
"""
import warnings

import numpy as np
from scipy.signal import welch
from sklearn.ensemble import HistGradientBoostingClassifier

from .config import FS, SEED
from .detection import detect_r_peaks
from .preprocessing import preprocess

FEATURES = ["rr_mean", "rr_sd", "rmssd", "pnn50", "rr_relative",
            "rr_vlf", "rr_lf", "rr_hf", "edr_vlf", "edr_lf", "edr_hf"]
BANDS = [(0.01, 0.05), (0.05, 0.15), (0.15, 0.40)]
CONTEXT = 2        # minutes on each side for the spectral features
RATE = 4.0         # Hz, resampling of the RR and EDR series
NEIGHBOURS = 2     # minutes before and after whose features are added (chosen by grouped CV)
SMOOTH = 7         # minutes averaged in the apnea probability (chosen by grouped CV)


def beat_series(signal, fs):
    """R-peak times (s), RR intervals (s, ending at each beat) and R amplitudes of one lead."""
    x = preprocess(signal, fs)
    peaks = detect_r_peaks(x, FS)
    t = peaks[1:] / FS
    rr = np.diff(peaks) / FS
    amp = x[peaks[1:]]
    # Drop implausible intervals and those far from their neighbours (missed or extra beats).
    local = np.convolve(rr, np.ones(5) / 5, mode="same")
    ok = (rr > 0.3) & (rr < 2.0) & (np.abs(rr - local) < 0.3 * local)
    return t[ok], rr[ok], amp[ok]


def _band_shares(t, values, start, stop):
    inside = (t >= start) & (t < stop)
    if inside.sum() < 20:
        return [np.nan] * len(BANDS)
    grid = np.arange(start, stop, 1 / RATE)
    series = np.interp(grid, t[inside], values[inside])
    f, p = welch(series - series.mean(), fs=RATE, nperseg=min(len(series), 512))
    total = p[(f >= BANDS[0][0]) & (f < BANDS[-1][1])].sum() + 1e-12
    return [p[(f >= lo) & (f < hi)].sum() / total for lo, hi in BANDS]


def minute_features(t, rr, amp, n_epochs, epoch=60, offset=0.0):
    """(n_epochs, len(FEATURES)) array for epochs of `epoch` seconds starting at `offset`;
    NaN where an epoch has too few beats."""
    median = np.median(rr) if len(rr) else np.nan
    out = np.full((n_epochs, len(FEATURES)), np.nan)
    centre = epoch / 2
    for m in range(n_epochs):
        start = offset + epoch * m
        inside = (t >= start) & (t < start + epoch)
        r = rr[inside]
        if len(r) >= epoch / 6:
            d = np.diff(r)
            out[m, :5] = [r.mean(), r.std(), np.sqrt(np.mean(d ** 2)), np.mean(np.abs(d) > 0.05),
                          r.mean() / median]
        mid = start + centre
        span = 60 * CONTEXT + 30
        out[m, 5:8] = _band_shares(t, rr, mid - span, mid + span)
        out[m, 8:] = _band_shares(t, amp, mid - span, mid + span)
    return out


def recording_features(signal, fs, n_minutes=None, epoch=60, offset=0.0):
    """Epoch features of a whole recording (one lead, mV); minutes by default."""
    t, rr, amp = beat_series(signal, fs)
    if n_minutes is None:
        n_minutes = int((len(signal) / fs - offset) // epoch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return minute_features(t, rr, amp, n_minutes, epoch, offset)


def with_neighbours(X, k=None):
    """Add the features of the k minutes before and after each minute (NaN at the edges)."""
    k = NEIGHBOURS if k is None else k
    parts = [X]
    for shift in range(1, k + 1):
        pad = np.full((shift, X.shape[1]), np.nan)
        parts += [np.vstack([pad, X[:-shift]]), np.vstack([X[shift:], pad])]
    return np.hstack(parts)


def smooth(p, width=None):
    """Moving average of per-minute probabilities over `width` minutes."""
    width = SMOOTH if width is None else width
    return np.convolve(np.pad(p, width // 2, mode="edge"), np.ones(width) / width, mode="valid")


class ApneaDetector:
    """Apnea probability for each minute of an overnight ECG."""

    def fit(self, recordings, labels):
        """`recordings`: list of (minutes, FEATURES) arrays; `labels`: list of 0/1 arrays."""
        X = np.vstack([with_neighbours(r) for r in recordings])
        self.model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                    random_state=SEED).fit(X, np.concatenate(labels))
        return self

    def predict_proba(self, minutes):
        """Smoothed apnea probability of every minute of one recording."""
        return smooth(self.model.predict_proba(with_neighbours(np.atleast_2d(minutes)))[:, 1])

    def summary(self, signal, fs, threshold=0.5):
        """Apnea minutes, their share and apnea minutes per hour for one recording."""
        p = self.predict_proba(recording_features(signal, fs))
        minutes = int((p >= threshold).sum())
        return {"minutes": len(p), "apnea_minutes": minutes,
                "apnea_minutes_per_hour": round(60 * minutes / max(len(p), 1), 1),
                "probability": p}

STAGE_NAMES = ["wake", "non-REM", "REM"]
STAGE_OF = {"W": "wake", "1": "non-REM", "2": "non-REM", "3": "non-REM", "4": "non-REM", "R": "REM"}


class SleepStager:
    """Awake, non-REM or REM for each 30-second epoch of an overnight ECG."""

    def fit(self, X, y):
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                    class_weight="balanced",
                                                    random_state=SEED).fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(np.atleast_2d(X))
