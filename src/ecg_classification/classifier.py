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
from .rhythm import ectopic_runs, hrv

# Default configuration per goal: the study's final choice (study.experiments.selected),
# the best validation score after tuning (mean of record-grouped CV on MIT-BIH DS1
# and tests on INCART and SVDB; results/tables/tuning.csv). Selection never looks
# at DS2, so a configuration that happens to score higher on DS2 is not picked.
DEFAULTS = {
    "aami4": {"model": "Gradient Boosting", "feature_set": "rr+wavelet",
              "params": {"learning_rate": 0.1, "max_leaf_nodes": 15}},
    "binary": {"model": "KNN", "feature_set": "rr", "params": {"n_neighbors": 31}},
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
        """Beats per class, mean heart rate, heart rate variability and ectopic runs."""
        n = len(self.label)
        counts = {c: int((self.label == c).sum()) for c in self.classes}
        return {
            "beats": n,
            "duration_s": float(self.time[-1] - self.time[0]) if n else 0.0,
            "heart_rate_bpm": float(60 / np.mean(self.rr)) if n else float("nan"),
            "counts": counts,
            "percent": {c: 100 * k / n if n else 0.0 for c, k in counts.items()},
            "hrv": hrv(self.rr, self.label),
            "ectopic_runs": ectopic_runs(self.label, self.classes),
        }

    def to_csv(self, path):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "rr_s", "label"])
            writer.writerows(zip(np.round(self.time, 4), np.round(self.rr, 4), self.label))

    def __str__(self):
        s = self.summary()
        minutes = s["duration_s"] / 60
        lines = [f"{s['beats']} beats in {minutes:.1f} min, mean heart rate "
                 f"{s['heart_rate_bpm']:.0f} bpm"]
        for c in self.classes:
            lines.append(f"  {c:<8} {s['counts'][c]:>7}  {s['percent'][c]:5.1f}%  "
                         f"{DESCRIPTIONS[c]}")
        h = s["hrv"]
        if h["nn_intervals"] >= 3:
            lines.append(f"Heart rate variability (normal beats): SDNN {h['sdnn_ms']:.0f} ms, "
                         f"RMSSD {h['rmssd_ms']:.0f} ms, pNN50 {h['pnn50_percent']:.1f}%")
        for c, r in s["ectopic_runs"].items():
            if r["single"] + r["pairs"] + r["runs_3_or_more"]:
                lines.append(f"{c} beats: {r['single']} single, {r['pairs']} pairs, "
                             f"{r['runs_3_or_more']} runs of 3 or more (longest {r['longest']})")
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
        default = DEFAULTS[task] if model is None and feature_set is None else {}
        self.model_name = model or DEFAULTS[task]["model"]
        self.feature_set = feature_set or DEFAULTS[task]["feature_set"]
        self.params = params if params is not None else default.get("params", {})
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


def evaluate_recording(clf, signal, fs, ref_samples, ref_symbols):
    """Classify a raw recording and compare it with reference annotations.

    Detected beats are paired with reference beats within 150 ms (AAMI EC57
    [aami-ec57]). Returns (true labels, predicted labels) of the paired beats
    that belong to the task, plus the numbers of missed and extra beats.
    """
    from .detection import match_beats
    from .labels import AAMI
    ref_samples, ref_symbols = np.asarray(ref_samples), np.asarray(ref_symbols)
    is_beat = np.isin(ref_symbols, list(AAMI))
    ref = np.round(ref_samples[is_beat] * FS / fs).astype(int)
    symbols = ref_symbols[is_beat]
    result = clf.classify(signal, fs)
    detected = np.round(result.time * FS).astype(int)
    pairs, missed, extra = match_beats(ref, detected)
    # Edge beats are dropped by segmentation, so pair only with classified beats.
    truth = np.array([TASKS[clf.task].get(AAMI[s], "") for s in symbols[pairs[:, 0]]])
    keep = truth != ""
    return truth[keep], result.label[pairs[keep, 1]], len(missed), len(extra)


def train_default(task="aami4", model=None, feature_set=None, params=None):
    """A BeatClassifier trained on MIT-BIH DS1 (downloads the database if needed)."""
    from .datasets import mitdb_split
    train, _ = mitdb_split()
    return BeatClassifier(task, model, feature_set, params).fit(train)


__all__ = ["BeatClassifier", "RecordingResult", "evaluate_recording", "train_default", "Beats"]
