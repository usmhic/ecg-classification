import numpy as np
from conftest import synthetic_ecg
from test_classifier import training_beats

from ecg_classification import BeatClassifier
from ecg_classification.classifier import evaluate_recording
from ecg_classification.rhythm import ectopic_runs, hrv, nn_intervals, runs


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


def test_rhythm_states_from_labels():
    from ecg_classification.rhythm import beat_states
    labels = np.array(list("NNNNVNVNVNVNNNNNNVNNVNNVNNNNNVVVVNNNN"))
    rr = np.where(labels == "V", 0.45, 0.8)
    st = beat_states(labels, rr)
    assert st["bigeminy"][3:11].all() and not st["bigeminy"][:3].any() and not st["bigeminy"][11]
    assert st["trigeminy"][15:24].all()
    assert st["vt"][29:33].all() and st["vt"].sum() == 4
    assert not st["slow"].any()


def test_af_features_separate_regular_from_irregular_rhythm():
    from ecg_classification.af import AFDetector, p_consistency, window_features, windows
    rng = np.random.default_rng(0)
    regular = 0.8 + 0.02 * rng.standard_normal(640)
    irregular = rng.uniform(0.4, 1.2, 640)
    p_wave = np.exp(-0.5 * ((np.arange(216) - 30) / 6.0) ** 2)
    sinus = p_wave + 0.02 * rng.standard_normal((640, 216))      # same P wave every beat
    fib = 0.3 * rng.standard_normal((640, 216))                  # no regular P wave
    assert window_features(irregular[:64])[0] > 3 * window_features(regular[:64])[0]
    assert p_consistency(sinus[:128]) > 0.9 > 0.3 > p_consistency(fib[:128])
    _, Xr = windows(regular, sinus)
    _, Xi = windows(irregular, fib)
    X, y = np.vstack([Xr, Xi]), np.r_[np.zeros(len(Xr)), np.ones(len(Xi))]
    det = AFDetector().fit(X, y)
    assert det.predict_proba(Xi).min() > 0.5 > det.predict_proba(Xr).max()
    p = det.beat_probability(np.r_[regular, irregular], np.vstack([sinus, fib]))
    assert p[:500].mean() < 0.5 < p[-500:].mean()


def test_bbb_goal_reads_annotation_symbols():
    from ecg_classification.beats import segment
    from ecg_classification.classifier import task_data
    from ecg_classification.preprocessing import preprocess
    signal, peaks, _ = synthetic_ecg(fs=360, seconds=30)
    symbols = np.resize(np.array(list("NLRAVF")), len(peaks))
    beats = segment(preprocess(signal, 360), peaks, symbols)
    _, y = task_data(beats, "bbb")
    assert set(y) == {"N", "LBBB", "RBBB", "S", "V", "F"}


def test_intervals_next_to_ventricular_beats_are_left_out():
    from ecg_classification.af import without_ventricular
    assert without_ventricular(np.array(list("NNVNN"))).tolist() == [True, False, False, True, True]
