"""R-peak detection and detection scoring.

Paper section: Methods, Beat detection.

`detect_r_peaks` follows the Pan-Tompkins algorithm [pan1985]:

1. band-pass 5-15 Hz to keep QRS energy (the paper used integer low- and
   high-pass filters at 200 Hz; a Butterworth filter with the same pass band is
   used here);
2. five-point derivative, to emphasise the steep QRS slopes;
3. squaring, to make every value positive and stress large slopes;
4. moving-window integration over 150 ms;
5. adaptive thresholds on the integrated signal (running signal and noise peak
   levels), a 200 ms refractory period, search-back with half the threshold when
   no beat is found within 1.66 times the average RR, and T-wave rejection for
   candidates within 360 ms of the previous beat whose slope is less than half of
   that beat's slope. When no beat is found for 3 s even so, while 6 or more
   candidates were rejected, the levels are learned again from the last 2 s
   (an addition, for long recordings whose amplitude changes).

The R peak is then placed at the largest absolute deflection of the
preprocessed ECG near each detection. This is a compact re-implementation for
offline use, not the original real-time code.

`match_beats` scores detections against reference annotations with the 150 ms
matching window of the AAMI EC57 standard [aami-ec57].
"""
import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from .config import (FS, INTEGRATION_WINDOW, MATCH_TOLERANCE, PEAK_SEARCH, QRS_BAND,
                     REFRACTORY, T_WAVE_WINDOW)


def _integrated(ecg, fs):
    """Steps 1-4: band-pass, derivative, squaring, moving-window integration."""
    sos = butter(1, QRS_BAND, btype="bandpass", fs=fs, output="sos")
    x = sosfiltfilt(sos, ecg)
    # Five-point derivative of Pan & Tompkins: (2x[n+2] + x[n+1] - x[n-1] - 2x[n-2]) / 8T
    slope = np.convolve(x, np.array([2, 1, 0, -1, -2]) * fs / 8, mode="same")
    width = max(1, int(INTEGRATION_WINDOW * fs))
    integrated = np.convolve(slope ** 2, np.ones(width) / width, mode="same")
    return integrated, np.abs(slope)


def detect_r_peaks(ecg, fs=FS):
    """Sample indices of the R peaks in a preprocessed single-lead ECG.

    `ecg` should already be band-passed (see preprocessing.preprocess).
    """
    ecg = np.asarray(ecg, dtype=float)
    integrated, slope = _integrated(ecg, fs)
    refractory = int(REFRACTORY * fs)
    candidates, _ = find_peaks(integrated, distance=refractory)
    if len(candidates) == 0:
        return np.array([], dtype=int)

    # Learning phase: initial signal and noise levels from the first 2 seconds.
    first = integrated[: int(2 * fs)]
    spk, npk = 0.25 * first.max(), 0.5 * first.mean()
    beats, rr, noise = [], [], []   # accepted beats, last 8 RR intervals, rejected candidates
    last_slope = 0.0
    half = int(0.075 * fs)

    for c in candidates:
        threshold = npk + 0.25 * (spk - npk)
        # Search back: no beat for 1.66 x the mean RR -> accept the largest
        # rejected candidate since the last beat if it passes half the threshold.
        if beats and len(rr) >= 2 and c - beats[-1] > 1.66 * np.mean(rr):
            missed = [n for n in noise if n > beats[-1] + refractory
                      and c - n > refractory and integrated[n] > 0.5 * threshold]
            if missed:
                best = max(missed, key=lambda n: integrated[n])
                rr = (rr + [best - beats[-1]])[-8:]
                beats.append(best)
                last_slope = slope[max(0, best - half): best + half].max()
                spk = 0.25 * integrated[best] + 0.75 * spk
                threshold = npk + 0.25 * (spk - npk)
                noise = []

        # Lost track (e.g. the ECG got smaller): no beat for 3 s even after
        # search-back, yet 6+ candidates were rejected, so learn the levels again.
        if beats and c - beats[-1] > 3 * fs and len(noise) >= 6:
            recent = integrated[max(0, c - int(2 * fs)): c + 1]
            spk, npk = 0.25 * recent.max(), 0.5 * recent.mean()
            threshold = npk + 0.25 * (spk - npk)

        level = integrated[c]
        c_slope = slope[max(0, c - half): c + half].max()
        is_t_wave = bool(beats) and c - beats[-1] < T_WAVE_WINDOW * fs and c_slope < 0.5 * last_slope
        if level > threshold and not is_t_wave:
            if beats:
                rr = (rr + [c - beats[-1]])[-8:]
            beats.append(c)
            last_slope = c_slope
            spk = 0.125 * level + 0.875 * spk
            noise = []
        else:
            npk = 0.125 * level + 0.875 * npk
            noise = (noise + [c])[-32:]   # only recent candidates can be search-back beats

    return np.unique(refine_peaks(ecg, np.array(beats, dtype=int), fs))


def refine_peaks(ecg, positions, fs=FS, search=PEAK_SEARCH):
    """Move each position to the largest absolute deflection within +/- `search` s.

    Annotated databases mark beats a few samples apart from the R peak (MIT-BIH
    annotations already sit on it), so this also centres reference beats.
    """
    positions = np.asarray(positions, dtype=int)
    if len(positions) == 0:
        return positions
    offsets = np.arange(-int(search * fs), int(search * fs) + 1)
    near = np.clip(positions[:, None] + offsets, 0, len(ecg) - 1)
    return near[np.arange(len(positions)), np.abs(ecg[near]).argmax(1)]


def match_beats(reference, detected, fs=FS, tolerance=MATCH_TOLERANCE):
    """Pair detections with reference beats (each used at most once).

    Returns (pairs, missed, extra): pairs is an array of (reference index,
    detected index); missed and extra are indices of unpaired beats.
    """
    reference, detected = np.asarray(reference), np.asarray(detected)
    tol = tolerance * fs
    pairs, used = [], np.zeros(len(detected), bool)
    if len(detected):
        nearest = np.searchsorted(detected, reference)
        for r, pos in enumerate(reference):
            options = [k for k in (nearest[r] - 1, nearest[r]) if 0 <= k < len(detected)
                       and not used[k] and abs(detected[k] - pos) <= tol]
            if options:
                k = min(options, key=lambda k: abs(detected[k] - pos))
                used[k] = True
                pairs.append((r, k))
    pairs = np.array(pairs, dtype=int).reshape(-1, 2)
    missed = np.setdiff1d(np.arange(len(reference)), pairs[:, 0])
    extra = np.flatnonzero(~used)
    return pairs, missed, extra


def detection_scores(reference, detected, fs=FS):
    """Sensitivity and positive predictive value of a detector [aami-ec57]."""
    pairs, missed, extra = match_beats(reference, detected, fs)
    tp = len(pairs)
    return {"tp": tp, "fn": len(missed), "fp": len(extra),
            "se": tp / max(tp + len(missed), 1), "ppv": tp / max(tp + len(extra), 1)}
