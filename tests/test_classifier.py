import numpy as np
import pytest
from conftest import synthetic_ecg

from ecg_classification import BeatClassifier, segment
from ecg_classification.beats import Beats
from ecg_classification.cli import main
from ecg_classification.preprocessing import preprocess


def training_beats():
    parts = []
    for seed in range(3):
        signal, peaks, labels = synthetic_ecg(fs=360, seconds=120, ectopic_every=4, seed=seed)
        parts.append(segment(preprocess(signal, 360), peaks, labels, record=f"syn/{seed}"))
    return Beats.concat(parts)


@pytest.fixture(scope="module")
def clf():
    return BeatClassifier("aami4", "Logistic Regression", "rr+morphology").fit(training_beats())


def test_classifier_labels_a_new_recording(clf):
    signal, peaks, labels = synthetic_ecg(fs=250, seconds=60, ectopic_every=4, seed=9)
    result = clf.classify(signal, fs=250)
    summary = result.summary()
    assert summary["beats"] == len(peaks) - 2
    truth = labels[1:-1]
    assert (result.label == truth).mean() > 0.95
    assert 60 < summary["heart_rate_bpm"] < 100


def test_binary_goal_uses_normal_and_abnormal(ecg):
    clf = BeatClassifier("binary", "Logistic Regression", "rr").fit(training_beats())
    result = clf.classify(ecg[0], fs=250)
    assert set(result.label) <= {"Normal", "Abnormal"}


def test_save_load_and_cli_predict(clf, tmp_path):
    path = tmp_path / "model.joblib"
    clf.save(path)
    signal, _, _ = synthetic_ecg(fs=250, seconds=30)
    np.save(tmp_path / "ecg.npy", signal)
    main(["predict", str(tmp_path / "ecg.npy"), "--model", str(path), "--fs", "250",
          "--out", str(tmp_path / "beats.csv")])
    rows = (tmp_path / "beats.csv").read_text().splitlines()
    assert rows[0] == "time_s,rr_s,label,af_probability" and len(rows) > 30


def test_cnn_trains_when_torch_is_installed():
    pytest.importorskip("torch")
    clf = BeatClassifier("aami4", "1D CNN", "waveform+rr", {"epochs": 2}).fit(training_beats())
    signal, _, _ = synthetic_ecg(fs=360, seconds=20, ectopic_every=4, seed=5)
    assert len(clf.classify(signal, 360).label) > 0


def test_unknown_options_are_rejected():
    with pytest.raises(ValueError):
        BeatClassifier("aami5")
    with pytest.raises(ValueError):
        BeatClassifier("aami4", feature_set="spectrum")
