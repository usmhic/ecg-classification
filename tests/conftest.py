"""Synthetic ECGs, so the tests need no download."""
import numpy as np
import pytest


def synthetic_ecg(fs=250, seconds=60, rr=0.8, ectopic_every=0, seed=0):
    """A clean-ish ECG: P, QRS and T waves as Gaussians, plus noise and baseline wander.

    Every `ectopic_every`-th beat is premature (0.6 x RR) with a wide, tall QRS and
    no P wave, a crude ventricular ectopic beat. Returns (signal, R-peak samples, labels).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    signal = 0.1 * np.sin(2 * np.pi * 0.2 * t) + 0.01 * rng.standard_normal(len(t))
    peaks, labels, now, k = [], [], 0.5, 0
    while now < seconds - 0.5:
        k += 1
        ectopic = ectopic_every and k % ectopic_every == 0
        if ectopic:
            now -= 0.4 * rr
        g = lambda c, w, a: a * np.exp(-0.5 * ((t - c) / w) ** 2)  # noqa: E731
        if ectopic:
            signal += g(now, 0.035, 1.6) + g(now + 0.3, 0.06, -0.4)
        else:
            signal += g(now - 0.16, 0.02, 0.12) + g(now, 0.010, 1.0) + g(now + 0.28, 0.04, 0.3)
        peaks.append(int(round(now * fs)))
        labels.append("V" if ectopic else "N")
        now += rr
    return signal, np.array(peaks), np.array(labels)


@pytest.fixture
def ecg():
    return synthetic_ecg()
