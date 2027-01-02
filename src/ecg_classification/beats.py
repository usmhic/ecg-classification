"""Beat segmentation: a fixed window around each R peak, plus RR intervals.

Paper section: Methods, Beat segmentation.

Each beat is the preprocessed signal from 0.20 s before to 0.40 s after its R
peak (216 samples at 360 Hz, as in v0). Its RR intervals (time since the
previous beat, time to the next one, the mean of the last 10 intervals and the
median of the whole recording) are the rhythm information used by de Chazal et
al. [dechazal2004]. The first and last beat of a recording have no neighbour
on one side and are dropped.
"""
from dataclasses import dataclass, fields

import numpy as np

from .config import AFTER, BEFORE, FS, LOCAL_RR_BEATS
from .detection import refine_peaks
from .labels import AAMI


@dataclass
class Beats:
    """All beats of one or more recordings. Row i of every array is beat i."""
    wave: np.ndarray      # (n, 216) preprocessed signal around the R peak, in mV
    pre_rr: np.ndarray    # seconds since the previous beat
    post_rr: np.ndarray   # seconds until the next beat
    local_rr: np.ndarray  # mean of the last LOCAL_RR_BEATS RR intervals
    avg_rr: np.ndarray    # median RR interval of the whole recording
    aami: np.ndarray      # AAMI class N, S, V, F or Q ("" when unknown)
    symbol: np.ndarray    # annotation symbol, e.g. N, L, R, A, V ("" when unknown)
    record: np.ndarray    # "<db>/<record id>", used to group beats by patient
    position: np.ndarray  # R-peak sample index in the preprocessed signal (FS Hz)

    def __len__(self):
        return len(self.aami)

    def subset(self, mask):
        return Beats(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})

    @staticmethod
    def concat(parts):
        return Beats(**{f.name: np.concatenate([getattr(p, f.name) for p in parts])
                        for f in fields(Beats)})


def segment(signal, positions, symbols=None, record="", fs=FS):
    """Cut a window around every beat that has a neighbour on both sides.

    signal    preprocessed ECG at `fs` Hz (see preprocessing.preprocess)
    positions sample index of every beat, from annotations or detect_r_peaks
    symbols   optional annotation symbol of every beat (mapped to AAMI classes)
    """
    positions = np.asarray(positions, dtype=int)
    rr = np.diff(positions) / fs                     # rr[k] = beat k -> beat k+1
    idx = np.arange(1, len(positions) - 1)           # beats with both neighbours
    cumsum = np.concatenate([[0], np.cumsum(rr)])
    start = np.maximum(idx - LOCAL_RR_BEATS, 0)
    local_rr = (cumsum[idx] - cumsum[start]) / np.maximum(idx - start, 1)

    pos = refine_peaks(signal, positions[idx], fs)
    before, after = int(BEFORE * fs), int(AFTER * fs)
    inside = (pos - before >= 0) & (pos + after <= len(signal))
    idx, pos, local_rr = idx[inside], pos[inside], local_rr[inside]

    if symbols is None:
        symbol = aami = np.full(len(idx), "", dtype="<U1")
    else:
        symbol = np.asarray(symbols)[idx].astype("<U1")
        aami = np.array([AAMI[s] for s in symbol], dtype="<U1")
    return Beats(
        wave=signal[pos[:, None] + np.arange(-before, after)].astype(np.float32),
        pre_rr=rr[idx - 1],
        post_rr=rr[idx],
        local_rr=local_rr,
        avg_rr=np.full(len(idx), np.median(rr) if len(rr) else np.nan),
        aami=aami,
        symbol=symbol,
        record=np.full(len(idx), record),
        position=pos,
    )
