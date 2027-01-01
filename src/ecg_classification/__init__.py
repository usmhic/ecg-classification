"""ECG heartbeat classification: from a raw single-lead ECG to one label per beat.

The modules follow the order of the method (and of the paper's Methods section):

    datasets       PhysioNet databases, the inter-patient MIT-BIH split
    preprocessing  resampling and band-pass filtering
    detection      Pan-Tompkins R-peak detection and detection scores
    beats          one window and RR intervals per beat
    features       feature blocks and feature sets
    models, cnn    the classifiers
    evaluation     metrics and record-level bootstrap intervals
    classifier     the whole pipeline in one object (BeatClassifier)
    study          the experiments and the generated report

REFERENCES.md maps every method to its source paper.

Example
-------
>>> from ecg_classification import train_default
>>> clf = train_default("aami4")            # trains on MIT-BIH DS1
>>> result = clf.classify(signal, fs=250)   # any single-lead ECG, in mV
>>> print(result)                           # beats per class and heart rate
"""
from .beats import Beats, segment
from .classifier import BeatClassifier, RecordingResult, train_default
from .detection import detect_r_peaks, detection_scores, match_beats
from .labels import AAMI, CLASSES, TASKS
from .preprocessing import preprocess

__version__ = "1.0.0"
__all__ = ["AAMI", "CLASSES", "TASKS", "Beats", "BeatClassifier", "RecordingResult",
           "detect_r_peaks", "detection_scores", "match_beats", "preprocess", "segment",
           "train_default"]
