import numpy as np

from conftest import synthetic_ecg
from ecg_classification import BeatClassifier
from ecg_classification.classifier import evaluate_recording
from ecg_classification.rhythm import ectopic_runs, hrv, nn_intervals, runs
from test_classifier import training_beats


def test_nn_intervals_skip_intervals_touching_an_ectopic_beat():
    labels = np.array(list("NNVNN"))
    rr = np.array([0.8, 0.8, 0.5, 1.1, 0.8])
    assert nn_intervals(rr, labels).tolist() == [0.8, 0.8]


def test_hrv_of_a_regular_rhythm_is_zero():
    h = hrv(np.full(100, 0.8), np.full(100, "N"))
    assert h["mean_nn_ms"] == 800 and h["sdnn_ms"] == 0 and h["rmssd_ms"] == 0


def test_rmssd_of_alternating_intervals():
    rr = np.tile([0.8, 0.9], 50)
    assert np.isclose(hrv(rr, np.full(100, "N"))["rmssd_ms"], 100)


def test_runs_and_ectopic_summary():
    labels = np.array(list("NVNVVNVVVVNS"))
    assert runs(labels, "V").tolist() == [1, 2, 4]
    r = ectopic_runs(labels, ["N", "S", "V", "F"])
    assert r["V"] == {"single": 1, "pairs": 1, "runs_3_or_more": 1, "longest": 4}
    assert r["S"]["single"] == 1 and r["F"]["longest"] == 0


def test_evaluate_recording_against_reference_labels():
    clf = BeatClassifier("aami4", "Logistic Regression", "rr+morphology").fit(training_beats())
    signal, peaks, labels = synthetic_ecg(fs=250, seconds=60, ectopic_every=4, seed=11)
    symbols = np.where(labels == "V", "V", "N")
    truth, pred, missed, extra = evaluate_recording(clf, signal, 250, peaks, symbols)
    assert missed <= 2 and extra == 0          # only the two edge beats may be missed
    assert (truth == pred).mean() > 0.95
