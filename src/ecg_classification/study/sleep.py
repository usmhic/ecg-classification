"""Sleep stages: apnea on the Apnea-ECG Database [penzel2000], sleep stages on the
MIT-BIH Polysomnographic Database [ichimaru1999].

apnea.csv:
- learning set (35 recordings): 5-fold cross-validation grouped by recording;
- test set (35 other recordings): the detector trained on the whole learning set.
Per minute: accuracy, sensitivity, specificity, AUROC. Per recording: how well the
estimated apnea minutes per hour follow the experts' count (correlation, mean
absolute error), and whether recordings with at least 5 apnea minutes per hour
are found.

sleep_stages.csv: awake / non-REM / REM for every 30-second epoch, leaving one
person out at a time (16 people; slp01a/b and slp02a/b are one person each).
"""
import warnings

import numpy as np
import pandas as pd
import wfdb
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from ..sleep import STAGE_NAMES, STAGE_OF, ApneaDetector, SleepStager, recording_features
from ..config import CACHE_DIR, CV_FOLDS, RAW_DIR
from ..diagnosis import BASE, _fetch_if_there
from .experiments import save_table

DB, VERSION = "apnea-ecg", "1.0.0"
LEARNING = [f"a{i:02d}" for i in range(1, 21)] + [f"b{i:02d}" for i in range(1, 6)] + \
           [f"c{i:02d}" for i in range(1, 11)]
TEST = [f"x{i:02d}" for i in range(1, 36)]
APNEA_RECORD = 5   # apnea minutes per hour from which a recording counts as apnea (this work)


def download():
    root = RAW_DIR / DB
    files = [f"{r}.{e}" for r in LEARNING + TEST for e in ("hea", "dat", "apn")]
    Parallel(n_jobs=8, prefer="threads")(
        delayed(_fetch_if_there)(f"{BASE}{DB}/{VERSION}/{f}", root / f)
        for f in files if not (root / f).exists())


def _record(record_id):
    path = str(RAW_DIR / DB / record_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = wfdb.rdrecord(path)
        ann = wfdb.rdann(path, "apn")
    y = (np.array(ann.symbol) == "A").astype(int)
    X = recording_features(record.p_signal[:, 0], record.fs, n_minutes=len(y))
    return X, y


def load():
    cache = CACHE_DIR / "apnea_minutes.npz"
    if not cache.exists():
        download()
        ids = LEARNING + TEST
        parts = Parallel(n_jobs=-1)(delayed(_record)(r) for r in ids)
        np.savez_compressed(cache, X=np.vstack([p[0] for p in parts]),
                            y=np.concatenate([p[1] for p in parts]),
                            record=np.concatenate([[r] * len(p[1]) for r, p in zip(ids, parts)]))
    with np.load(cache) as data:
        return data["X"], data["y"], data["record"]


def _scores(y, p, record):
    pred = p >= 0.5
    tp, tn = (pred & (y == 1)).sum(), (~pred & (y == 0)).sum()
    per = pd.DataFrame({"y": y, "pred": pred, "record": record}).groupby("record").mean() * 60
    true_apnea, found = per.y >= APNEA_RECORD, per.pred >= APNEA_RECORD
    return {"recordings": len(per), "minutes": len(y), "apnea_minutes": int(y.sum()),
            "accuracy": (pred == y).mean(), "se": tp / max(y.sum(), 1),
            "sp": tn / max((y == 0).sum(), 1), "auroc": roc_auc_score(y, p),
            "per_hour_r": np.corrcoef(per.y, per.pred)[0, 1],
            "per_hour_mae": (per.y - per.pred).abs().mean(),
            "apnea_recordings": int(true_apnea.sum()),
            "recording_accuracy": (true_apnea == found).mean()}


def run_apnea():
    X, y, record = load()
    split = lambda ids: ([X[record == r] for r in ids], [y[record == r] for r in ids])  # noqa: E731
    Xl, yl = split(LEARNING)
    oof = [None] * len(LEARNING)
    for tr, te in GroupKFold(CV_FOLDS).split(LEARNING, groups=LEARNING):
        detector = ApneaDetector().fit([Xl[i] for i in tr], [yl[i] for i in tr])
        for i in te:
            oof[i] = detector.predict_proba(Xl[i])
    detector = ApneaDetector().fit(Xl, yl)
    Xt, yt = split(TEST)
    pt = [detector.predict_proba(x) for x in Xt]
    names = lambda ids, parts: np.concatenate([[r] * len(p) for r, p in zip(ids, parts)])  # noqa: E731
    rows = [{"evaluation": "learning set, grouped CV",
             **_scores(np.concatenate(yl), np.concatenate(oof), names(LEARNING, yl))},
            {"evaluation": "test set (other people)",
             **_scores(np.concatenate(yt), np.concatenate(pt), names(TEST, yt))}]
    print(pd.DataFrame(rows).round(3).T, flush=True)
    save_table(rows, "apnea")
    from joblib import dump
    (CACHE_DIR / "models").mkdir(parents=True, exist_ok=True)
    dump(detector, CACHE_DIR / "models" / "apnea.joblib")

PSG = ("slpdb", "1.0.0")


def _person(record_id):
    return record_id[:5] if record_id[:5] in ("slp01", "slp02") else record_id


def _psg_record(record_id):
    path = str(RAW_DIR / PSG[0] / record_id)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = wfdb.rdrecord(path, channels=[0])   # the ECG is the first signal
        ann = wfdb.rdann(path, "st")
    stage = np.array([STAGE_OF.get(a.split()[0] if a.split() else "", "") for a in ann.aux_note])
    start = ann.sample[0] / record.fs
    X = recording_features(record.p_signal[:, 0], record.fs, n_minutes=len(stage), epoch=30, offset=start)
    return X, stage


def load_psg():
    cache = CACHE_DIR / "sleep_epochs.npz"
    if not cache.exists():
        root = RAW_DIR / PSG[0]
        _fetch_if_there(f"{BASE}{PSG[0]}/{PSG[1]}/RECORDS", root / "RECORDS")
        ids = (root / "RECORDS").read_text().split()
        files = [f"{r}.{e}" for r in ids for e in ("hea", "dat", "st")]
        Parallel(n_jobs=8, prefer="threads")(
            delayed(_fetch_if_there)(f"{BASE}{PSG[0]}/{PSG[1]}/{f}", root / f)
            for f in files if not (root / f).exists())
        parts = Parallel(n_jobs=-1)(delayed(_psg_record)(r) for r in ids)
        np.savez_compressed(cache, X=np.vstack([p[0] for p in parts]),
                            y=np.concatenate([p[1] for p in parts]),
                            person=np.concatenate([[_person(r)] * len(p[1]) for r, p in zip(ids, parts)]))
    with np.load(cache) as data:
        return data["X"], data["y"], data["person"]


def run_sleep_stages():
    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
    X, y, person = load_psg()
    keep = y != ""   # movement time and unscored epochs
    X, y, person = X[keep], y[keep], person[keep]
    pred = np.empty(len(y), dtype=object)
    for p in np.unique(person):
        test = person == p
        pred[test] = SleepStager().fit(X[~test], y[~test]).predict(X[test])
    pred = pred.astype(str)
    rows = [{"stage": "all", "epochs": len(y), "accuracy": (pred == y).mean(),
             "balanced_accuracy": balanced_accuracy_score(y, pred), "kappa": cohen_kappa_score(y, pred),
             "majority_class_accuracy": pd.Series(y).value_counts(normalize=True).iloc[0]}]
    for s in STAGE_NAMES:
        t, f = y == s, pred == s
        rows.append({"stage": s, "epochs": int(t.sum()), "se": (t & f).sum() / max(t.sum(), 1),
                     "ppv": (t & f).sum() / max(f.sum(), 1),
                     "f1": f1_score(y, pred, labels=[s], average="macro")})
    print(pd.DataFrame(rows).round(3), flush=True)
    save_table(rows, "sleep_stages")


STAGES = {"apnea": run_apnea, "sleep_stages": run_sleep_stages}
