import numpy as np
from conftest import synthetic_ecg

from ecg_classification import twelve_lead as tl
from ecg_classification.sleep import FEATURES as APNEA_FEATURES
from ecg_classification.sleep import ApneaDetector, minute_features


def twelve_lead_ecg(fs=500, rr=0.8):
    one, _, _ = synthetic_ecg(fs=fs, seconds=10, rr=rr)
    gains = np.array([1.0, 1.2, 0.3, -1.0, 0.4, 0.7, -0.6, -0.3, 0.5, 1.1, 1.0, 0.8])
    return one[:, None] * gains


def test_measurements_of_a_synthetic_12_lead_ecg_are_plausible():
    f = tl.measure(twelve_lead_ecg(), 500)
    assert abs(f["hr"] - 75) < 2
    assert 30 <= f["qrs"] <= 100
    assert 100 <= f["pr"] <= 250
    assert 250 <= f["qt"] <= 480
    assert len(tl.vector(f)) == len(tl.FEATURES)
    assert -90 < f["qrs_axis"] < 90   # positive in I and aVF


def test_flags_follow_the_measurements():
    f = {"qtc_bazett": 480, "pr": 220, "qrs": 130, "qrs_axis": -45, "hr": 50,
         **{f"r_{lead}": 1.0 for lead in tl.LEADS}, **{f"s_{lead}": -0.2 for lead in tl.LEADS}}
    found = tl.flags(f)
    assert found["long_qt"] and found["first_degree_av_block"] and found["wide_qrs"]
    assert found["left_axis_deviation"] and found["bradycardia"]
    assert not found["tachycardia"] and not found["low_voltage"]


def test_apnea_cycle_shows_in_the_very_low_band():
    t = np.cumsum(np.full(1200, 0.8))
    steady = np.full(len(t), 0.8)
    cycling = 0.8 + 0.1 * np.sin(2 * np.pi * 0.03 * t)   # a 33-second apnea cycle
    amp = np.ones(len(t))
    a = minute_features(t, steady + 0.001 * np.random.default_rng(0).standard_normal(len(t)), amp, 10)
    b = minute_features(t, cycling, amp, 10)
    vlf = APNEA_FEATURES.index("rr_vlf")
    assert np.nanmean(b[3:7, vlf]) > np.nanmean(a[3:7, vlf]) + 0.3


def test_apnea_detector_gives_one_probability_per_minute():
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((200, len(APNEA_FEATURES))), rng.integers(0, 2, 200)
    assert ApneaDetector().fit([X[:120], X[120:]], [y[:120], y[120:]]).predict_proba(X).shape == (200,)
