import numpy as np

from ecg_classification.preprocessing import bandpass, preprocess, resample


def test_resample_changes_length_by_the_rate_ratio():
    x = np.random.default_rng(0).standard_normal(1000)
    assert len(resample(x, 250)) == 1440
    assert len(resample(x, 360)) == 1000


def test_bandpass_removes_offset_and_keeps_peak_in_place():
    fs = 360
    t = np.arange(10 * fs) / fs
    spike = np.exp(-0.5 * ((t - 5) / 0.01) ** 2)
    y = bandpass(spike + 2.0)                    # constant offset of 2 mV
    assert abs(np.median(y)) < 0.01
    assert abs(np.argmax(y) - np.argmax(spike)) <= 1   # zero phase: no delay


def test_preprocess_handles_missing_samples():
    x = np.ones(2000)
    x[100] = np.nan
    assert np.isfinite(preprocess(x, 360)).all()
