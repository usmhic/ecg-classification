"""12-lead diagnosis: PTB-XL labels, features and one model per condition.

Paper section: Methods, 12-lead diagnosis.

PTB-XL [wagner2020] holds 21,799 ten-second 12-lead ECGs of 18,869 patients, each
labelled by cardiologists with SCP-ECG statements. The statements fall into four
groups, used as in the PTB-XL benchmark [strodthoff2021]:

- superclass: 5 diagnostic classes (normal, myocardial infarction, ST/T change,
  conduction disturbance, hypertrophy);
- subclass: their 23 diagnostic subclasses (for example anterior infarction,
  left bundle branch block, left ventricular hypertrophy);
- form: 19 statements about the shape of the waves (for example abnormal QRS,
  low voltage, premature ventricular complex);
- rhythm: 12 rhythm statements (for example sinus rhythm, atrial fibrillation,
  sinus tachycardia).

Each recording can have several labels, so each condition gets its own yes/no
model (one-vs-rest) on the features of twelve_lead.py. PTB-XL's own patient-wise
folds are used: folds 1-8 to train, fold 9 to choose the model, fold 10 to test.
A patient's recordings are all in one fold, so the test patients are never seen
in training. Conditions with fewer than 50 training or 5 test recordings are
left out, because their score would mean little.
"""
import ast
import urllib.error
import warnings

import numpy as np
import pandas as pd
import wfdb
from joblib import Parallel, delayed, dump, load
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import twelve_lead
from .config import CACHE_DIR, RAW_DIR, SEED
from .datasets import _fetch

GROUPS = ["superclass", "subclass", "form", "rhythm"]
MIN_TRAIN, MIN_TEST = 50, 5
BASE = "https://physionet-open.s3.amazonaws.com/"
PTBXL = ("ptb-xl", "1.0.3")
PTBXL_PLUS = ("ptb-xl-plus", "1.0.1")


def download():
    """PTB-XL 100 Hz records and tables, and the 12SL and Uni-G features of PTB-XL+ [strodthoff2023]."""
    root = RAW_DIR / "ptb-xl"
    for name in ("ptbxl_database.csv", "scp_statements.csv"):
        if not (root / name).exists():
            _fetch(f"{BASE}{PTBXL[0]}/{PTBXL[1]}/{name}", root / name)
    for program in ("12sl", "unig"):   # two commercial programs' measurements, for comparison
        plus = RAW_DIR / "ptb-xl-plus" / f"{program}_features.csv"
        if not plus.exists():
            _fetch(f"{BASE}{PTBXL_PLUS[0]}/{PTBXL_PLUS[1]}/features/{program}_features.csv", plus)
    table = pd.read_csv(root / "ptbxl_database.csv")
    files = [f"{name}.{ext}" for name in table.filename_lr for ext in ("hea", "dat")]
    missing = [f for f in files if not (root / f).exists()]
    Parallel(n_jobs=8, prefer="threads")(
        delayed(_fetch_if_there)(f"{BASE}{PTBXL[0]}/{PTBXL[1]}/{f}", root / f) for f in missing)


def _fetch_if_there(url, path):
    try:
        _fetch(url, path, attempts=3)
    except urllib.error.HTTPError as err:
        if err.code != 404:   # one PTB-XL 100 Hz record is missing on the mirror
            raise


def database():
    """PTB-XL's table (one row per recording) with the scp codes as dictionaries."""
    table = pd.read_csv(RAW_DIR / "ptb-xl" / "ptbxl_database.csv", index_col="ecg_id")
    table["scp_codes"] = table.scp_codes.apply(ast.literal_eval)
    return table


def labels(table):
    """Yes/no label tables, one per group (recordings x conditions)."""
    scp = pd.read_csv(RAW_DIR / "ptb-xl" / "scp_statements.csv", index_col=0)
    sets = {
        "superclass": lambda codes: {scp.diagnostic_class[c] for c in codes
                                     if c in scp.index and scp.diagnostic[c] == 1},
        "subclass": lambda codes: {scp.diagnostic_subclass[c] for c in codes
                                   if c in scp.index and scp.diagnostic[c] == 1},
        "form": lambda codes: {c for c in codes if c in scp.index and scp.form[c] == 1},
        "rhythm": lambda codes: {c for c in codes if c in scp.index and scp.rhythm[c] == 1},
    }
    out = {}
    for group, pick in sets.items():
        chosen = table.scp_codes.apply(lambda d: pick(d.keys()))
        names = sorted(set().union(*chosen))
        out[group] = pd.DataFrame({n: chosen.apply(lambda s, n=n: n in s) for n in names},
                                  index=table.index).astype(int)
    return out


def descriptions():
    """Plain description of every label name."""
    scp = pd.read_csv(RAW_DIR / "ptb-xl" / "scp_statements.csv", index_col=0)
    out = scp.description.to_dict()
    out.update({"NORM": "normal ECG", "MI": "myocardial infarction", "STTC": "ST/T change",
                "CD": "conduction disturbance", "HYP": "hypertrophy",
                # subclasses that group several statements
                "_AVB": "AV block (first, second or third degree)",
                "ISCA": "ischemia in anterior leads", "ISCI": "ischemia in inferior leads",
                "LAFB/LPFB": "left anterior or posterior fascicular block",
                "SEHYP": "septal hypertrophy", "PMI": "posterior myocardial infarction"})
    return out


def _features_of(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            record = wfdb.rdrecord(str(path))
            return twelve_lead.vector(twelve_lead.measure(record.p_signal, record.fs))
        except Exception:   # missing file, or no beats found
            return twelve_lead.vector(None)


def load_features():
    """Feature table of every PTB-XL recording (built once, then read from the cache)."""
    cache = CACHE_DIR / "ptbxl_features.csv.gz"
    if cache.exists():
        table = pd.read_csv(cache, index_col="ecg_id")
        if list(table.columns) == twelve_lead.FEATURES:
            return table
    download()
    table = database()
    rows = Parallel(n_jobs=-1, batch_size=32)(
        delayed(_features_of)(RAW_DIR / "ptb-xl" / f) for f in table.filename_lr)
    out = pd.DataFrame(np.array(rows), index=table.index, columns=twelve_lead.FEATURES)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache)
    return out


def make_model(name):
    """The two model types compared on fold 9."""
    if name == "Gradient Boosting":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=2000))


class Diagnoser:
    """One yes/no model per condition on 12-lead features; probabilities per condition."""

    def __init__(self, model="Gradient Boosting"):
        self.model, self.models = model, {}

    def fit(self, X, Y):
        for name in Y.columns:
            self.models[name] = make_model(self.model).fit(np.asarray(X), Y[name].values)
        return self

    def predict_proba(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return pd.DataFrame({n: m.predict_proba(X)[:, 1] for n, m in self.models.items()})

    def save(self, path):
        dump(self, path)

    @staticmethod
    def load(path):
        return load(path)


class AgeSex:
    """Age (years) and sex estimated from the same features [attia2019]."""

    def fit(self, X, age, male):
        keep = ~np.isnan(age)
        self.age = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)
        self.age.fit(X[keep], age[keep])
        self.sex = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED)
        self.sex.fit(X, male)
        return self

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return self.age.predict(X), self.sex.predict_proba(X)[:, 1]


def diagnose(signal, fs, diagnoser=None, top=None):
    """Measurements, textbook findings and (with a fitted Diagnoser) condition probabilities
    for one 12-lead recording ((samples, 12) in mV, leads in twelve_lead.LEADS order)."""
    features = twelve_lead.measure(signal, fs)
    if features is None:
        raise ValueError("fewer than two beats found")
    out = {"measurements": {k: round(float(features[k]), 1) for k in twelve_lead.MEASUREMENTS},
           "findings": [k for k, v in twelve_lead.flags(features).items() if v]}
    if diagnoser is not None:
        p = diagnoser.predict_proba(twelve_lead.vector(features)[None]).iloc[0]
        out["conditions"] = p.sort_values(ascending=False).head(top).round(3).to_dict()
    return out
