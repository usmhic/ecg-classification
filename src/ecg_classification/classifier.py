"""End-to-end beat classification of a whole ECG recording.

Paper section: Methods (the full pipeline) and the usage example.

    raw ECG -> preprocess -> detect R peaks -> segment beats -> features -> classifier

`BeatClassifier` is trained on annotated beats (by default MIT-BIH DS1) and can
then label every beat of a new, unannotated recording with an AAMI class
(N, S, V, F) or, for the binary goal, Normal vs Abnormal.

This is a research tool. It has not been validated for clinical use.
"""
import csv
from dataclasses import dataclass

import joblib
import numpy as np

from .beats import Beats, segment
from .config import FS, MAX_TRAIN_PER_CLASS, SEED
from .detection import detect_r_peaks
from .features import ALL_SETS, build
from .labels import CLASSES, DESCRIPTIONS, TASKS
from .models import fit, make_model
from .preprocessing import preprocess

# Default configuration per goal: the best validation score in the study (mean of
# record-grouped CV on MIT-BIH DS1 and tests on INCART and SVDB; see
# study.experiments.validation_scores and results/tables/external.csv). Selection
# never looks at DS2. These are untuned; the `tuning` stage may change them.
DEFAULTS = {
    "aami4": {"model": "Gradient Boosting", "feature_set": "rr+wavelet"},
    "binary": {"model": "Logistic Regression", "feature_set": "rr"},
}


def task_data(beats, task):
    """Keep the beats that belong to the task (drops Q) and return their labels."""
    beats = beats.subset(np.isin(beats.aami, list(TASKS[task])))
    return beats, np.array([TASKS[task][a] for a in beats.aami])


def capped(aami, seed=SEED, limit=MAX_TRAIN_PER_CLASS):
    """Indices of a training set with at most `limit` beats per AAMI class."""
    rng = np.random.default_rng(seed)
    keep = [rng.permutation(np.flatnonzero(aami == c))[:limit] for c in np.unique(aami)]
    return np.sort(np.concatenate(keep))


@dataclass
class RecordingResult:
    """Beat-by-beat labels of one recording."""
    time: np.ndarray      # seconds from the start of the recording
    label: np.ndarray     # predicted class of each beat
    rr: np.ndarray        # seconds since the previous beat
    classes: list

    def summary(self):
        """Beat count and share per class, and the mean heart rate."""
        n = len(self.label)
        counts = {c: int((self.label == c).sum()) for c in self.classes}
        return {
            "beats": n,
            "heart_rate_bpm": float(60 / np.mean(self.rr)) if n else float("nan"),
            "counts": counts,
            "percent": {c: 100 * k / n if n else 0.0 for c, k in counts.items()},
        }

    def to_csv(self, path):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "rr_s", "label"])
            writer.writerows(zip(np.round(self.time, 4), np.round(self.rr, 4), self.label))

    def __str__(self):
        s = self.summary()
        lines = [f"{s['beats']} beats, mean heart rate {s['heart_rate_bpm']:.0f} bpm"]
        for c in self.classes:
            lines.append(f"  {c:<8} {s['counts'][c]:>7}  {s['percent'][c]:5.1f}%  "
                         f"{DESCRIPTIONS[c]}")
        return "\n".join(lines)


class BeatClassifier:
    """Classify heartbeats with one feature set and one model.

    task         "aami4" (N, S, V, F) or "binary" (Normal vs Abnormal)
    model        a name from models.make_model, e.g. "Random Forest"
    feature_set  a name from features.ALL_SETS, e.g. "rr+wavelet"
    params       hyperparameters passed to the model
    """

    def __init__(self, task="aami4", model=None, feature_set=None, params=None):
        if task not in TASKS:
            raise ValueError(f"task must be one of {list(TASKS)}")
        self.task = task
        self.model_name = model or DEFAULTS[task]["model"]
        self.feature_set = feature_set or DEFAULTS[task]["feature_set"]
        self.params = params or {}
        if self.feature_set not in ALL_SETS:
            raise ValueError(f"feature_set must be one of {list(ALL_SETS)}")
        self.classes = CLASSES[task]

    def features(self, beats):
        return build(beats, ALL_SETS[self.feature_set])[0]

    def fit(self, beats):
        """Train on annotated beats (their `aami` field gives the labels)."""
        beats, y = task_data(beats, self.task)
        keep = capped(beats.aami)
        self.model_ = fit(make_model(self.model_name, **self.params),
                          self.features(beats)[keep], y[keep])
        return self

    def predict_beats(self, beats):
        """Class of every beat in a Beats object."""
        if len(beats) == 0:
            return np.array([], dtype=str)
        return self.model_.predict(self.features(beats))

    def classify(self, signal, fs, peaks=None):
        """Label every beat of a raw single-lead ECG recording (in mV).

        signal  1-D array of samples at `fs` Hz
        peaks   optional R-peak sample indices at `fs` Hz; detected when omitted
        """
        ecg = preprocess(signal, fs)
        if peaks is None:
            peaks = detect_r_peaks(ecg)
        else:
            peaks = np.round(np.asarray(peaks) * FS / fs).astype(int)
        beats = segment(ecg, peaks)
        return RecordingResult(time=beats.position / FS, label=self.predict_beats(beats),
                               rr=beats.pre_rr, classes=self.classes)

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


def train_default(task="aami4", model=None, feature_set=None, params=None):
    """A BeatClassifier trained on MIT-BIH DS1 (downloads the database if needed)."""
    from .datasets import mitdb_split
    train, _ = mitdb_split()
    return BeatClassifier(task, model, feature_set, params).fit(train)


__all__ = ["BeatClassifier", "RecordingResult", "train_default", "Beats"]
