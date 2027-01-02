import numpy as np
import pytest

from ecg_classification.beats import segment
from ecg_classification.features import ALL_SETS, build
from ecg_classification.preprocessing import preprocess


@pytest.fixture
def beats(ecg):
    signal, peaks, labels = ecg
    x = preprocess(signal, 250)
    return segment(x, np.round(peaks * 360 / 250).astype(int), labels)


def test_segment_drops_the_edge_beats_and_keeps_216_samples(ecg, beats):
    _, peaks, _ = ecg
    assert len(beats) == len(peaks) - 2
    assert beats.wave.shape[1] == 216


def test_rr_intervals(beats):
    assert np.allclose(beats.pre_rr, 0.8, atol=0.01)
    assert np.allclose(beats.post_rr, 0.8, atol=0.01)
    assert np.allclose(beats.avg_rr, 0.8, atol=0.01)


def test_unlabelled_beats_have_empty_class(ecg):
    signal, peaks, _ = ecg
    b = segment(preprocess(signal, 250), np.round(peaks * 360 / 250).astype(int))
    assert set(b.aami) == {""}


@pytest.mark.parametrize("name,count", [
    ("v0", 8), ("rr", 6), ("morphology", 36), ("wavelet", 73), ("rr+amplitude", 12),
    ("rr+morphology", 42), ("rr+wavelet", 79), ("all", 121), ("waveform+rr", 222)])
def test_feature_set_sizes(beats, name, count):
    X, names = build(beats, ALL_SETS[name])
    assert X.shape == (len(beats), count) == (len(beats), len(names))
    assert np.isfinite(X).all()
