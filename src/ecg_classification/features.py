"""Feature sets. Each is built from small, named blocks of features.

Paper section: Methods, Features.

Blocks
- amplitude : 6 summary statistics of the beat window (the v0 features)
- rr        : 6 rhythm features: RR before/after, local and record RR, and RR
              normalised by the record median. RR intervals and the local and
              average RR are from de Chazal et al. [dechazal2004]; dividing by the
              record's own average follows Mondejar-Guerra et al. [mondejar2019],
              which makes them less dependent on each patient's heart rate.
- morphology: the beat waveform itself, averaged over 6-sample blocks (36
              values): a down-sampled waveform, as in the morphology features of
              de Chazal et al. [dechazal2004]
- wavelet   : Daubechies-4 [daubechies1988] discrete wavelet coefficients
              (Mallat's multiresolution decomposition [mallat1989], computed with
              PyWavelets [lee2019]): approximation at level 4 and details at
              levels 3-4 (73 values), as used for beat classification by
              Mondejar-Guerra et al. [mondejar2019]
- waveform  : the full-resolution beat (216 values), used only by the CNN
"""
import numpy as np
import pywt


def amplitude(b):
    x = b.wave
    cols = [x.mean(1), x.std(1), x.min(1), x.max(1), x.max(1) - x.min(1),
            np.sqrt((x ** 2).mean(1))]
    return np.column_stack(cols), ["mean", "std", "min", "max", "range", "rms"]


def rr(b):
    cols = [b.pre_rr, b.post_rr, b.local_rr, b.avg_rr,
            b.pre_rr / b.avg_rr, b.post_rr / b.avg_rr]
    return np.column_stack(cols), ["pre_rr", "post_rr", "local_rr", "avg_rr",
                                   "pre_rr_norm", "post_rr_norm"]


def v0_rr(b):
    return np.column_stack([b.pre_rr, b.post_rr]), ["rr_before", "rr_after"]


def morphology(b, block=6):
    x = b.wave - np.median(b.wave, axis=1, keepdims=True)   # remove baseline offset
    x = x.reshape(len(x), -1, block).mean(2)
    return x, [f"morph_{i}" for i in range(x.shape[1])]


def wavelet(b):
    cA4, cD4, cD3, _, _ = pywt.wavedec(b.wave, "db4", level=4, axis=1)
    x = np.hstack([cA4, cD4, cD3])
    names = ([f"cA4_{i}" for i in range(cA4.shape[1])] + [f"cD4_{i}" for i in range(cD4.shape[1])]
             + [f"cD3_{i}" for i in range(cD3.shape[1])])
    return x, names


def waveform(b):
    return b.wave, [f"wave_{i}" for i in range(b.wave.shape[1])]


# Feature sets compared with the classical models.
FEATURE_SETS = {
    "v0": [amplitude, v0_rr],          # baseline: the 8 features of v0
    "rr": [rr],
    "morphology": [morphology],
    "wavelet": [wavelet],
    "rr+amplitude": [rr, amplitude],
    "rr+morphology": [rr, morphology],
    "rr+wavelet": [rr, wavelet],
    "all": [rr, amplitude, morphology, wavelet],
}
# The CNN learns its own features from the raw beat; RR features are appended.
# The first 216 columns are the waveform, the last 6 are the RR block.
CNN_FEATURES = [waveform, rr]
# Every feature set, the CNN's included.
CNN_SET = "waveform+rr"
ALL_SETS = {**FEATURE_SETS, CNN_SET: CNN_FEATURES}


def build(beats, blocks):
    """Feature matrix (n_beats x n_features) and the feature names."""
    parts = [block(beats) for block in blocks]
    X = np.hstack([p[0] for p in parts]).astype(np.float32)
    return X, [name for p in parts for name in p[1]]
