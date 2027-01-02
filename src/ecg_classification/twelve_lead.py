"""12-lead ECG: median beat, wave boundaries, intervals and diagnosis features.

Paper section: Methods, 12-lead diagnosis.

A standard 12-lead ECG is usually a 10-second recording. Its beats are aligned
on the R peak and averaged into one median beat per lead, which removes noise
and keeps the shape of a typical beat. From the median beat:

1. Wave boundaries. The spatial velocity (how fast the 12 leads change together)
   is high inside the QRS complex and low outside it, so the QRS onset and offset
   are the points where it falls below a fraction of its peak. The end of the T
   wave is found with the tangent method: the steepest downslope after the T peak
   is extended until it reaches the baseline (median over the three leads with
   the largest T wave), then moved 24 ms later, the median gap to 12SL on the
   training folds. The P wave is the largest wave
   before the QRS. This is a simple version of standard methods; the thresholds
   were set on PTB-XL training folds against the 12SL program's values in
   PTB-XL+ [strodthoff2023] (this work).
2. Intervals: PR, QRS, QT and the heart-rate corrected QTc of Bazett [bazett1920]
   and Fridericia [fridericia1920], and the frontal QRS and T axes from the net
   areas in leads I and aVF.
3. Per-lead amplitudes: P, Q, R, S, the ST level at the J point and 60 ms
   later, the T wave, and the QRS and T areas. With the intervals, the axes and
   beat-to-beat features (heart rate, irregularity, how much single beats differ
   from the median) they form the diagnosis features.

`flags` turns the measurements into the common textbook findings (long QT,
first-degree AV block, wide QRS, axis deviation, low voltage, slow or fast
rate). The QT and QRS cut-offs follow the AHA/ACCF/HRS recommendations
[rautaharju2009, surawicz2009]; the others are the usual textbook values. All
are checked against the cardiologists' labels of PTB-XL [wagner2020].
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from .af import window_features
from .detection import detect_r_peaks
from .preprocessing import resample

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
FS12 = 500                  # working rate, Hz
BEFORE, AFTER = 0.30, 0.65  # s kept before and after the R peak in the median beat
QRS_ON, QRS_OFF = 0.06, 0.06  # fraction of the peak spatial velocity (set on training folds)
P_ON = 0.50                 # fraction of the P-wave peak (set on training folds)
PER_LEAD = ["p", "q", "r", "s", "st_j", "st_60", "t", "qrs_area", "t_area"]
GLOBAL = ["hr", "rr_sd", "rmssd", "nrmssd", "tpr", "entropy", "beat_corr_min", "beat_corr_median",
          "pr", "qrs", "qt", "qtc_bazett", "qtc_fridericia", "qrs_axis", "t_axis", "p_found"]
FEATURES = GLOBAL + [f"{name}_{lead}" for lead in LEADS for name in PER_LEAD]
MEASUREMENTS = ["hr", "pr", "qrs", "qt", "qtc_bazett", "qtc_fridericia", "qrs_axis", "t_axis"]


def prepare(signal, fs):
    """(samples, 12) raw ECG in mV at any rate -> filtered (samples, 12) at FS12."""
    signal = np.nan_to_num(np.asarray(signal, dtype=float))
    x = np.column_stack([resample(signal[:, k], fs, FS12) for k in range(signal.shape[1])])
    sos = butter(3, (0.5, 40.0), btype="bandpass", fs=FS12, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def _smooth(x, seconds):
    width = max(1, int(seconds * FS12))
    return np.convolve(x, np.ones(width) / width, mode="same")


def median_beat(x):
    """Median beat (window, 12), R-peak positions and the aligned single beats."""
    magnitude = np.sqrt((x ** 2).sum(1))
    peaks = detect_r_peaks(magnitude, FS12)
    before, after = int(BEFORE * FS12), int(AFTER * FS12)
    inside = peaks[(peaks >= before) & (peaks + after < len(x))]
    if len(inside) < 2:
        return None, peaks, None
    beats = np.stack([x[p - before: p + after] for p in inside])
    return np.median(beats, 0), peaks, beats


T_LEADS = 3          # leads with the largest T wave used for its end
T_END_SHIFT = 0.024  # s; the tangent ends this much before 12SL's T end on training folds


def _tangent_end(base, start, stop):
    """End of the T wave: median, over the leads with the largest T, of the point where
    the tangent at the steepest return towards the baseline crosses zero."""
    smooth = np.column_stack([_smooth(base[:, k], 0.010) for k in range(base.shape[1])])
    window = smooth[start:stop]
    edge = len(window) - int(0.06 * FS12)   # a peak at the window's end is the next wave
    if edge < 2:
        return stop
    peaks = np.abs(window[:edge]).argmax(0)
    size = np.abs(window[peaks, np.arange(window.shape[1])])
    leads = [k for k in np.argsort(size)[::-1] if peaks[k] < edge - int(0.02 * FS12)][:T_LEADS]
    ends = []
    for k in leads:
        w, peak = window[:, k], peaks[k]
        slope = np.diff(w[peak:]) * np.sign(w[peak])   # negative while returning to baseline
        if slope.min() < 0:
            j = peak + int(slope.argmin())
            ends.append(min(j + abs(w[j]) / -slope.min(), len(w) - 1))
    return start + int(round(np.median(ends))) if ends else stop

def boundaries(beat, rr):
    """Sample positions (p_on, p_peak, qrs_on, qrs_off, t_peak, t_end) in the median beat.

    p_on and p_peak are None when no P wave is found.
    """
    r = int(BEFORE * FS12)
    ms = FS12 / 1000
    velocity = _smooth(np.sqrt((np.diff(beat, axis=0) ** 2).sum(1)), 0.010)
    peak = velocity[r - int(60 * ms): r + int(60 * ms)].max()
    on = r - int(20 * ms)
    while on > int(40 * ms) and velocity[on] > QRS_ON * peak:
        on -= 1
    off = r + int(20 * ms)
    while off < len(velocity) - 1 and velocity[off] > QRS_OFF * peak:
        off += 1

    base = beat - beat[on - int(20 * ms): on - int(5 * ms)].mean(0)
    rms = _smooth(np.sqrt((base ** 2).mean(1)), 0.020)
    t_stop = min(len(rms) - 1, r + int(min(0.65, 0.75 * rr) * FS12))
    t_start = off + int(60 * ms)
    if t_start >= t_stop - int(20 * ms):
        t_peak = t_end = t_stop
    else:
        t_peak = t_start + int(rms[t_start:t_stop].argmax())
        t_end = min(t_stop, _tangent_end(base, t_start, t_stop) + int(T_END_SHIFT * FS12))
    p_start, p_stop = max(0, on - int(300 * ms)), on - int(30 * ms)
    p_on = p_peak = None
    if p_stop - p_start > int(40 * ms):
        low = _smooth(np.sqrt((base ** 2).mean(1)), 0.030)
        p_peak = p_start + int(low[p_start:p_stop].argmax())
        level = low[p_peak]
        if level > 0.02 and level > 1.25 * np.median(low[p_start:p_stop]):
            p_on = p_peak
            while p_on > p_start and low[p_on] > P_ON * level:
                p_on -= 1
        else:
            p_peak = None
    return p_on, p_peak, on, off, t_peak, t_end


def measure(signal, fs):
    """Feature dictionary of one 12-lead recording ((samples, 12) in mV), or None."""
    x = prepare(signal, fs)
    beat, peaks, beats = median_beat(x)
    if beat is None:
        return None
    rr = np.diff(peaks) / FS12
    mean_rr = float(rr.mean())
    p_on, p_peak, on, off, t_peak, t_end = boundaries(beat, mean_rr)
    ms = FS12 / 1000
    base = beat - beat[on - int(20 * ms): on - int(5 * ms)].mean(0)

    f = {"hr": 60 / mean_rr, "rr_sd": float(rr.std() * 1000),
         "rmssd": float(np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000) if len(rr) > 1 else 0.0}
    f.update(zip(["nrmssd", "tpr", "entropy"], window_features(rr) if len(rr) >= 4 else [0.0] * 3))
    flat = beats.reshape(len(beats), -1)
    corr = [np.corrcoef(b, beat.ravel())[0, 1] for b in flat]
    f["beat_corr_min"], f["beat_corr_median"] = float(np.min(corr)), float(np.median(corr))

    qt = (t_end - on) / FS12
    f.update(pr=(on - p_on) / ms if p_on is not None else np.nan, qrs=(off - on) / ms,
             qt=qt * 1000, qtc_bazett=qt / np.sqrt(mean_rr) * 1000,
             qtc_fridericia=qt / np.cbrt(mean_rr) * 1000, p_found=float(p_on is not None))
    qrs_net = base[on:off].sum(0) / FS12
    t_net = base[off:t_end].sum(0) / FS12 if t_end > off else np.zeros(12)
    lead = {name: k for k, name in enumerate(LEADS)}
    f["qrs_axis"] = float(np.degrees(np.arctan2(qrs_net[lead["aVF"]], qrs_net[lead["I"]])))
    f["t_axis"] = float(np.degrees(np.arctan2(t_net[lead["aVF"]], t_net[lead["I"]])))

    r = int(BEFORE * FS12)
    qrs = base[on:off + 1]
    r_at = qrs.argmax(0)
    for k, name in enumerate(LEADS):
        q = qrs[: r_at[k] + 1, k]
        s = qrs[r_at[k]:, k]
        p = base[p_on: on, k] if p_on is not None else np.zeros(1)
        t = base[off: t_end + 1, k] if t_end > off else np.zeros(1)
        values = [p[np.abs(p).argmax()], min(0.0, q.min()), max(0.0, qrs[:, k].max()), min(0.0, s.min()),
                  base[off, k], base[min(off + int(60 * ms), len(base) - 1), k], t[np.abs(t).argmax()],
                  qrs_net[k], t_net[k]]
        f.update({f"{n}_{name}": float(v) for n, v in zip(PER_LEAD, values)})
    f["_boundaries"] = (p_on, p_peak, on, off, t_peak, t_end, r)
    return f


def vector(features):
    """Feature dictionary -> array in FEATURES order (NaN where missing)."""
    if features is None:
        return np.full(len(FEATURES), np.nan)
    return np.array([features.get(name, np.nan) for name in FEATURES], dtype=float)


FLAGS = {
    # name: (description, rule on the measurements)
    "long_qt": ("QTc (Bazett) 460 ms or more", lambda f: f["qtc_bazett"] >= 460),
    "first_degree_av_block": ("PR over 200 ms", lambda f: f["pr"] > 200),
    "wide_qrs": ("QRS 120 ms or more", lambda f: f["qrs"] >= 120),
    "left_axis_deviation": ("QRS axis below -30 degrees", lambda f: f["qrs_axis"] < -30),
    "right_axis_deviation": ("QRS axis above 90 degrees", lambda f: f["qrs_axis"] > 90),
    "low_voltage": ("QRS under 0.5 mV in every limb lead",
                    lambda f: max(f[f"r_{lead}"] - f[f"s_{lead}"] for lead in LEADS[:6]) < 0.5),
    "bradycardia": ("heart rate under 60 per minute", lambda f: f["hr"] < 60),
    "tachycardia": ("heart rate over 100 per minute", lambda f: f["hr"] > 100),
}


def flags(features):
    """Which textbook findings the measurements show (NaN measurements give False)."""
    out = {}
    for name, (_, rule) in FLAGS.items():
        with np.errstate(invalid="ignore"):
            try:
                out[name] = bool(rule(features))
            except (KeyError, TypeError):
                out[name] = False
    return out
