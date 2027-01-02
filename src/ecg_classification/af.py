"""Atrial fibrillation (AF) detection from RR intervals.

Paper section: Methods, Rhythm.

In AF the ventricles beat irregularly, so the RR intervals become erratic. The
recording is cut into windows of 128 beats (64-beat steps; the length with the best
record-grouped cross-validation on the AF Database among 32, 64 and 128), and each window is
described by the three RR statistics of Dash et al. [dash2009]:

- normalised RMSSD: the root mean square of successive RR differences divided
  by the mean RR;
- turning point ratio: the share of intervals that are a local peak or trough,
  compared with the 2/3 expected for a random series;
- Shannon entropy of the RR histogram (16 bins).

A fourth value checks the atrial activity: in AF there are no regular P
waves, so the segment before each R peak (200 to 61 ms) stops looking the same
from beat to beat. It is the median correlation of each beat's P-wave segment
with the window's median segment. Detecting AF from the absence of P waves is
the approach of Ladavich and Ghoraani [ladavich2015]; this simpler consistency
measure is this work.

The 5% shortest and longest intervals of a window are removed first, so a
single ectopic beat does not look like AF. When beat labels are known, the
intervals that end or start at a ventricular beat are removed too (this work):
on MIT-BIH this cuts false alarms from frequent ventricular beats. Dash et al. combine the statistics
with fixed thresholds; here a logistic regression combines them (this work).
It is trained on the MIT-BIH Atrial Fibrillation Database [moody1983] and tested
on the MIT-BIH Arrhythmia Database, whose patients it has never seen.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WINDOW, STEP = 128, 64
MODEL_FILE = Path(__file__).with_name("af_model.json")
FEATURES = ["nrmssd", "tpr", "entropy", "p_consistency"]


def _trim(rr):
    lo, hi = np.percentile(rr, [5, 95])
    kept = rr[(rr >= lo) & (rr <= hi)]
    return kept if len(kept) >= 8 else rr


def window_features(rr):
    """The three statistics of one window of RR intervals (seconds)."""
    rr = _trim(np.asarray(rr, dtype=float))
    nrmssd = np.sqrt(np.mean(np.diff(rr) ** 2)) / rr.mean()
    mid = rr[1:-1]
    turning = ((mid > rr[:-2]) & (mid > rr[2:])) | ((mid < rr[:-2]) & (mid < rr[2:]))
    tpr = turning.mean() / (2 / 3)
    counts, _ = np.histogram(rr, bins=16)
    p = counts[counts > 0] / counts.sum()
    entropy = -(p * np.log2(p)).sum() / np.log2(16)
    return np.array([nrmssd, tpr, entropy])


def p_consistency(wave):
    """Median correlation of each beat's P-wave segment with the window's median one."""
    x = wave - np.median(wave, axis=1, keepdims=True)
    P = x[:, :50]                                # 200 to 61 ms before the R peak
    t = np.median(P, axis=0)
    a, t = P - P.mean(1, keepdims=True), t - t.mean()
    return float(np.median((a @ t) / np.sqrt((a ** 2).sum(1) * (t ** 2).sum() + 1e-12)))


def windows(rr, wave, window=WINDOW, step=STEP):
    """Start index and feature row of every window of a beat sequence.

    rr    RR interval of each beat (s); wave  its 216-sample window (beats.Beats.wave)
    """
    rr = np.asarray(rr, dtype=float)
    starts = np.arange(0, len(rr) - window + 1, step)
    X = np.array([np.r_[window_features(rr[s:s + window]), p_consistency(wave[s:s + window])]
                  for s in starts]).reshape(-1, len(FEATURES))
    return starts, X


def without_ventricular(labels):
    """Beats whose RR interval neither ends nor starts at a ventricular beat."""
    v = np.asarray(labels) == "V"
    return ~(v | np.r_[v[1:], False])


class AFDetector:
    """Logistic regression on the window statistics; probability of AF per window."""

    def fit(self, X, y):
        self.model_ = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
        self.model_.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)[:, 1]

    def beat_probability(self, rr, wave, labels=None, window=WINDOW, step=STEP):
        """AF probability of every beat: the mean over the windows that contain it.

        With `labels`, beats whose interval touches a ventricular (V) beat are left
        out, and take the probability of the nearest beat kept.
        """
        rr = np.asarray(rr, dtype=float)
        if labels is not None:
            keep = without_ventricular(labels)
            if keep.sum() >= window:
                inner = self.beat_probability(rr[keep], wave[keep], None, window, step)
                kept = np.flatnonzero(keep)
                nearest = np.clip(np.searchsorted(kept, np.arange(len(rr))), 0, len(kept) - 1)
                return inner[nearest]
        starts, X = windows(rr, wave, window, step)
        total, count = np.zeros(len(rr)), np.zeros(len(rr))
        if len(starts):
            for s, p in zip(starts, self.predict_proba(X)):
                total[s:s + window] += p
                count[s:s + window] += 1
        with np.errstate(invalid="ignore"):
            return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    def save(self, path=MODEL_FILE):
        scaler, lr = self.model_[0], self.model_[-1]
        path.write_text(json.dumps({"features": FEATURES, "window": WINDOW, "step": STEP,
                                    "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                                    "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
                                   indent=1))

    @staticmethod
    def available(path=MODEL_FILE):
        """Whether a fitted detector for the current features is saved."""
        path = Path(path)
        return path.exists() and json.loads(path.read_text()).get("features") == FEATURES

    @classmethod
    def load(cls, path=MODEL_FILE):
        """The detector fitted by the study (stage `rhythm`), shipped with the package."""
        p = json.loads(Path(path).read_text())
        det = cls()
        scaler = StandardScaler()
        scaler.mean_, scaler.scale_ = np.array(p["mean"]), np.array(p["scale"])
        scaler.var_, scaler.n_features_in_ = scaler.scale_ ** 2, len(p["mean"])
        lr = LogisticRegression()
        lr.coef_, lr.intercept_ = np.array([p["coef"]]), np.array([p["intercept"]])
        lr.classes_ = np.array([0, 1])
        lr.n_features_in_ = len(p["coef"])
        det.model_ = make_pipeline(scaler, lr)
        return det
