"""PhysioNet databases [goldberger2000]: download, read and cut into labelled beats.

Paper section: Methods, Data.

Every recording goes through the same steps:
1. read one lead (MLII for MIT-BIH, lead II for INCART, ECG1 for SVDB);
2. resample to 360 Hz and band-pass filter (preprocessing.py);
3. cut a window around each annotated beat and compute its RR intervals (beats.py).

The result for a whole database is cached in data/cache/beats_<db>.npz.

The inter-patient split of MIT-BIH into DS1 (training) and DS2 (test) is the one
of de Chazal et al. [dechazal2004], with one change kept from v0 (see DS1).
"""
import time
import urllib.error
import urllib.request
import warnings
from dataclasses import fields

import numpy as np
import wfdb
from joblib import Parallel, delayed

from .beats import Beats, segment
from .config import CACHE_DIR, FS, RAW_DIR
from .labels import AAMI
from .preprocessing import preprocess

# All three are PhysioNet databases with beat-by-beat cardiologist annotations.
DATASETS = {
    "mitdb": {
        "name": "MIT-BIH Arrhythmia",
        "lead": "MLII",
        "url": "https://physionet.org/content/mitdb/1.0.0/",
        "reference": "moody2001",
    },
    "incartdb": {
        "name": "St Petersburg INCART 12-lead",
        "lead": "II",
        "url": "https://physionet.org/content/incartdb/1.0.0/",
        "reference": "incartdb",
    },
    "svdb": {
        "name": "MIT-BIH Supraventricular",
        "lead": "ECG1",
        "url": "https://physionet.org/content/svdb/1.0.0/",
        "reference": "greenwald1990",
    },
}
# Used only for atrial fibrillation (rhythm labels, no beat classes).
RHYTHM_DATASETS = {
    "afdb": {"name": "MIT-BIH Atrial Fibrillation", "lead": None,
             "url": "https://physionet.org/content/afdb/1.0.0/", "reference": "moody1983"},
}
VERSION = "1.0.0"
# PhysioNet itself first, then its official open-data mirror on AWS.
MIRRORS = ["https://physionet.org/files/{db}/{version}/",
           "https://physionet-open.s3.amazonaws.com/{db}/{version}/"]

# Inter-patient split of de Chazal et al. (2004). As in v0, record 202 is moved
# from DS2 to DS1 because records 201 and 202 come from the same subject; this
# makes the two sets fully subject-disjoint. Paced records (102, 104, 107, 217)
# are excluded, as recommended by the AAMI EC57 standard [aami-ec57].
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "202", "203", "205", "207", "208", "209", "215",
       "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233",
       "234"]



def _fetch(url, path, attempts=5):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(5)


def download(db):
    """Download a database once (signals + reference annotations).

    Files already present are skipped, so an interrupted download resumes.
    """
    target = RAW_DIR / db
    done = target / ".complete"
    if done.exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    for i, mirror in enumerate(MIRRORS):
        base = mirror.format(db=db, version=VERSION)
        try:
            _fetch(base + "RECORDS", target / "RECORDS", attempts=2)
            for record_id in (target / "RECORDS").read_text().split():
                for ext in ("hea", "dat", "atr"):
                    path = target / f"{record_id}.{ext}"
                    if not path.exists():
                        try:
                            _fetch(f"{base}{record_id}.{ext}", path, attempts=2)
                        except urllib.error.HTTPError as err:
                            if not (err.code == 404 and ext == "dat"):
                                raise   # two AF Database records have no signal file
            break
        except Exception:
            if i == len(MIRRORS) - 1:
                raise
    done.touch()


def records(db):
    """Record ids used in the study for one database."""
    if db == "mitdb":
        return DS1 + DS2
    return sorted(p.stem for p in (RAW_DIR / db).glob("*.hea"))


def read_wfdb(path, lead=None, annotator=None):
    """One lead of a WFDB record: (signal in mV, sampling rate, header, annotations).

    `lead` is a signal name such as "MLII" (default: the first signal). Uses the
    wfdb readers that exist in every wfdb version (newer ones mark them deprecated).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        header = wfdb.rdheader(path)
        channel = header.sig_name.index(lead) if lead else 0
        record = wfdb.rdrecord(path, channels=[channel])
        ann = wfdb.rdann(path, annotator) if annotator else None
    return record.p_signal[:, 0], record.fs, header, ann


def load_signal(db, record_id):
    """One lead resampled to FS and filtered, plus annotations on the new time base."""
    raw, fs, _, ann = read_wfdb(str(RAW_DIR / db / record_id), DATASETS[db]["lead"], "atr")
    samples = np.round(ann.sample * FS / fs).astype(int)
    return preprocess(raw, fs), samples, np.array(ann.symbol)


def extract_beats(db, record_id):
    """Every annotated beat of one recording, with its AAMI class."""
    signal, samples, symbols = load_signal(db, record_id)
    is_beat = np.isin(symbols, list(AAMI))
    return segment(signal, samples[is_beat], symbols[is_beat], record=f"{db}/{record_id}")


def load_beats(db):
    """All beats of a database, built once and then read from the cache."""
    cache = CACHE_DIR / f"beats_{db}.npz"
    if cache.exists():
        with np.load(cache) as data:
            if {f.name for f in fields(Beats)} - set(data.files):
                cache.unlink()   # made by an older version: rebuild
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
