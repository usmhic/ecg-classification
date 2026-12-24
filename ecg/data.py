"""Download PhysioNet databases and turn each recording into labelled beats.

Every recording goes through the same steps:
1. read one lead (MLII for MIT-BIH, lead II for INCART, ECG1 for SVDB);
2. resample to 360 Hz so all databases share one time base;
3. band-pass filter (0.5-40 Hz);
4. centre a fixed window on the R peak of every annotated beat and compute
   its RR intervals from the annotations.

The result for a whole database is cached in data/cache/<db>.npz.
"""
import time
from dataclasses import dataclass, fields
from fractions import Fraction

import numpy as np
import wfdb
from joblib import Parallel, delayed
from scipy.signal import butter, resample_poly, sosfiltfilt

from .config import (AAMI, AFTER, BANDPASS, BEFORE, CACHE_DIR, DATASETS, DS1, DS2,
                     FS, LOCAL_RR_BEATS, PEAK_SEARCH, RAW_DIR)


@dataclass
class Beats:
    """All beats of one or more recordings. Row i of every array is beat i."""
    wave: np.ndarray      # (n, 216) filtered signal around the R peak, in mV
    pre_rr: np.ndarray    # seconds since the previous beat
    post_rr: np.ndarray   # seconds until the next beat
    local_rr: np.ndarray  # mean of the last LOCAL_RR_BEATS RR intervals
    avg_rr: np.ndarray    # median RR interval of the whole recording
    aami: np.ndarray      # AAMI class: N, S, V, F or Q
    record: np.ndarray    # "<db>/<record id>", used to group beats by patient

    def __len__(self):
        return len(self.aami)

    def subset(self, mask):
        return Beats(**{f.name: getattr(self, f.name)[mask] for f in fields(self)})

    @staticmethod
    def concat(parts):
        return Beats(**{f.name: np.concatenate([getattr(p, f.name) for p in parts])
                        for f in fields(Beats)})


def download(db, attempts=5):
    """Download a database once (signals + reference annotations).

    Records are fetched one at a time and retried, because long PhysioNet
    downloads are sometimes interrupted; files already complete are skipped.
    """
    target = RAW_DIR / db
    done = target / ".complete"
    if done.exists():
        return
    for record_id in wfdb.get_record_list(db):
        for attempt in range(attempts):
            try:
                wfdb.dl_database(db, dl_dir=str(target), records=[record_id], annotators=["atr"])
                break
            except Exception:
                if attempt == attempts - 1:
                    raise
                time.sleep(10)
    done.touch()


def records(db):
    """Record ids used in the study for one database."""
    if db == "mitdb":
        return DS1 + DS2
    return sorted(p.stem for p in (RAW_DIR / db).glob("*.hea"))


def load_signal(db, record_id):
    """One lead resampled to FS and filtered, plus annotations on the new time base."""
    path = str(RAW_DIR / db / record_id)
    header = wfdb.rdheader(path)
    channel = header.sig_name.index(DATASETS[db]["lead"])
    record = wfdb.rdrecord(path, channels=[channel])
    ann = wfdb.rdann(path, "atr")

    signal = np.nan_to_num(record.p_signal[:, 0])
    ratio = Fraction(FS, int(record.fs))
    if ratio != 1:
        signal = resample_poly(signal, ratio.numerator, ratio.denominator)
    sos = butter(3, BANDPASS, btype="bandpass", fs=FS, output="sos")
    signal = sosfiltfilt(sos, signal)

    samples = np.round(ann.sample * FS / record.fs).astype(int)
    return signal, samples, np.array(ann.symbol)


def extract_beats(db, record_id):
    """Cut every annotated beat that has a neighbour on both sides."""
    signal, samples, symbols = load_signal(db, record_id)
    is_beat = np.isin(symbols, list(AAMI))
    samples, symbols = samples[is_beat], symbols[is_beat]

    rr = np.diff(samples) / FS                       # rr[k] = beat k -> beat k+1
    idx = np.arange(1, len(samples) - 1)             # beats with both neighbours
    cumsum = np.concatenate([[0], np.cumsum(rr)])
    start = np.maximum(idx - LOCAL_RR_BEATS, 0)
    local_rr = (cumsum[idx] - cumsum[start]) / (idx - start)

    # Centre each window on the R peak: the largest absolute deflection within
    # +/- 50 ms of the annotation. MIT-BIH annotations already sit there, but
    # other databases mark beats a few samples earlier or later.
    search = np.arange(-int(PEAK_SEARCH * FS), int(PEAK_SEARCH * FS) + 1)
    near = np.clip(samples[idx, None] + search, 0, len(signal) - 1)
    pos = near[np.arange(len(idx)), np.abs(signal[near]).argmax(1)]

    before, after = int(BEFORE * FS), int(AFTER * FS)
    inside = (pos - before >= 0) & (pos + after <= len(signal))
    idx, pos, local_rr = idx[inside], pos[inside], local_rr[inside]

    return Beats(
        wave=signal[pos[:, None] + np.arange(-before, after)].astype(np.float32),
        pre_rr=rr[idx - 1],
        post_rr=rr[idx],
        local_rr=local_rr,
        avg_rr=np.full(len(idx), np.median(rr)),
        aami=np.array([AAMI[s] for s in symbols[idx]]),
        record=np.full(len(idx), f"{db}/{record_id}"),
    )


def load_beats(db):
    """All beats of a database, built once and then read from the cache."""
    cache = CACHE_DIR / f"{db}.npz"
    if not cache.exists():
        download(db)
        parts = Parallel(n_jobs=-1)(delayed(extract_beats)(db, r) for r in records(db))
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **vars(Beats.concat(parts)))
    with np.load(cache) as data:
        return Beats(**{f.name: data[f.name] for f in fields(Beats)})


def mitdb_split():
    """The inter-patient MIT-BIH split: (DS1 training beats, DS2 test beats)."""
    beats = load_beats("mitdb")
    record_ids = np.array([r.split("/")[1] for r in beats.record])
    return beats.subset(np.isin(record_ids, DS1)), beats.subset(np.isin(record_ids, DS2))
