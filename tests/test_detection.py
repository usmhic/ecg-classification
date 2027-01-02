import numpy as np
from conftest import synthetic_ecg

from ecg_classification.detection import detect_r_peaks, detection_scores, match_beats
from ecg_classification.preprocessing import preprocess


def test_pan_tompkins_finds_every_beat(ecg):
    signal, peaks, _ = ecg
    found = detect_r_peaks(preprocess(signal, 250))
    scores = detection_scores(np.round(peaks * 360 / 250), found)
    assert scores["se"] == 1.0 and scores["ppv"] == 1.0


def test_detector_copes_with_premature_wide_beats():
    signal, peaks, _ = synthetic_ecg(fs=500, ectopic_every=5)
    found = detect_r_peaks(preprocess(signal, 500))
    scores = detection_scores(np.round(peaks * 360 / 500), found)
    assert scores["se"] > 0.98 and scores["ppv"] > 0.98


def test_match_beats_counts_missed_and_extra():
    reference = np.array([100, 400, 700, 1000])
    detected = np.array([105, 690, 1500])          # 400 and 1000 missed, 1500 extra
    pairs, missed, extra = match_beats(reference, detected, fs=360)
    assert pairs.tolist() == [[0, 0], [2, 1]]
    assert missed.tolist() == [1, 3]
    assert extra.tolist() == [2]


def test_no_signal_no_beats():
    assert len(detect_r_peaks(np.zeros(3600))) == 0
