"""Study stages on PTB-XL: 12-lead diagnoses, intervals, textbook findings, age and sex.

Every stage trains on PTB-XL folds 1-8, chooses on fold 9 and reports fold 10,
whose patients are in no other fold [wagner2020]. Confidence intervals resample
fold-10 patients.

- diagnosis: one yes/no model per condition, four label groups (diagnosis.py)
- intervals: PR, QRS, QT, QTc, axes against 12SL, and 12SL against Uni-G for scale
- findings:  long QT, AV block, wide QRS, axis, low voltage, rate rules against the labels
- age_sex:   age and sex estimated from the ECG features [attia2019]
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import diagnosis as dg
from .. import twelve_lead as tl
from ..config import CACHE_DIR, N_BOOTSTRAP, RAW_DIR, SEED
from .experiments import save_table

MODELS = ["Gradient Boosting", "Logistic Regression"]
MODEL_DIR = CACHE_DIR / "models"


def _data():
    X, table = dg.load_features(), dg.database()
    return X.loc[table.index], table


def _patient_draws(patients, n=N_BOOTSTRAP):
    """Bootstrap resamples of patients, as arrays of row indices."""
    codes, index = np.unique(patients, return_inverse=True)
    rows = [np.flatnonzero(index == k) for k in range(len(codes))]
    rng = np.random.default_rng(SEED)
    return [np.concatenate([rows[k] for k in rng.integers(0, len(codes), len(codes))]) for _ in range(n)]


def _auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def run_diagnosis():
    """diagnosis_models.csv: macro AUROC of both model types on folds 9 and 10 per group.
    diagnosis.csv: per condition, the AUROC on fold 10 of the model chosen on fold 9.
    The chosen model of each group is saved to data/cache/models/."""
    X, table = _data()
    fold = table.strat_fold.values
    train, val, test = fold <= 8, fold == 9, fold == 10
    draws = _patient_draws(table.patient_id.values[test])
    names = dg.descriptions()
    summary, rows = [], []
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for group, Y in dg.labels(table).items():
        Y = Y.loc[X.index]
        keep = [c for c in Y if Y[c][train].sum() >= dg.MIN_TRAIN and Y[c][test].sum() >= dg.MIN_TEST]
        fitted = {}
        for model in MODELS:
            d = dg.Diagnoser(model).fit(X[train], Y.loc[train, keep])
            pv, pt = d.predict_proba(X[val]), d.predict_proba(X[test])
            fitted[model] = (d, pt)
            macro = lambda rows, p: np.nanmean([_auc(Y.loc[rows, c].values, p[c]) for c in keep])  # noqa: E731
            summary.append({"group": group, "model": model, "conditions": len(keep),
                            "fold9_macro_auroc": macro(val, pv), "fold10_macro_auroc": macro(test, pt)})
            print(summary[-1], flush=True)
        best = max((s for s in summary if s["group"] == group), key=lambda s: s["fold9_macro_auroc"])
        d, pt = fitted[best["model"]]
        d.save(MODEL_DIR / f"diagnosis_{group}.joblib")
        yt = Y.loc[test, keep].values
        macro = [np.nanmean([_auc(yt[i, k], pt.values[i, k]) for k in range(len(keep))]) for i in draws]
        best["ci_low"], best["ci_high"] = np.percentile(macro, [2.5, 97.5])
        best["chosen"] = True
        for k, c in enumerate(keep):
            values = [_auc(yt[i, k], pt.values[i, k]) for i in draws[:200]]
            rows.append({"group": group, "code": c, "description": names.get(c, c),
                         "train": int(Y.loc[train, c].sum()), "test": int(yt[:, k].sum()),
                         "auroc": _auc(yt[:, k], pt.values[:, k]),
                         "ci_low": np.nanpercentile(values, 2.5), "ci_high": np.nanpercentile(values, 97.5)})
    for s in summary:
        s.setdefault("chosen", False)
    save_table(summary, "diagnosis_models")
    save_table(rows, "diagnosis")


REFERENCE = {"pr": "PR_Int_Global", "qrs": "QRS_Dur_Global", "qt": "QT_Int_Global",
             "qtc_bazett": "QT_IntBazett_Global", "hr": "HR_Ventr_Global",
             "qrs_axis": ("R_AxisFrontal_Global", "QRS_AxisFront_Global"),
             "t_axis": "T_AxisFront_Global"}


def _reference(program):
    path = RAW_DIR / "ptb-xl-plus" / f"{program}_features.csv"
    columns = [c if isinstance(c, str) else c[program == "unig"] for c in REFERENCE.values()]
    ref = pd.read_csv(path, index_col="ecg_id", usecols=["ecg_id"] + columns)
    return ref[columns].set_axis(list(REFERENCE), axis=1)


def _agreement(a, b):
    d = (a - b).dropna()
    both = pd.concat([a, b], axis=1).dropna()
    return {"n": len(d), "bias": d.mean(), "mae": d.abs().mean(), "median_abs_error": d.abs().median(),
            "within_20": (d.abs() <= 20).mean(), "r": both.corr().iloc[0, 1]}


def run_intervals():
    """intervals.csv: this package's measurements against 12SL on fold 10, and, for scale,
    two commercial programs (12SL against Uni-G) on the same recordings [strodthoff2023]."""
    X, table = _data()
    test = X[table.strat_fold.values == 10]
    sl, unig = _reference("12sl"), _reference("unig")
    rows = []
    for m in REFERENCE:
        ours, ref, other = test[m], sl[m].reindex(test.index), unig[m].reindex(test.index)
        if m.endswith("axis"):   # compare angles on the circle
            ours = ref + ((ours - ref + 180) % 360 - 180)
            other = ref + ((other - ref + 180) % 360 - 180)
        rows.append({"measurement": m, "compared": "this package vs 12SL", **_agreement(ours, ref)})
        rows.append({"measurement": m, "compared": "Uni-G vs 12SL", **_agreement(other, ref)})
    print(pd.DataFrame(rows).round(3), flush=True)
    save_table(rows, "intervals")


def _finding_truth(table, labels):
    """Reference label of each finding from the cardiologists' statements in PTB-XL."""
    codes = table.scp_codes.apply(lambda d: set(d))
    def has(*c):
        return codes.apply(lambda s: bool(s & set(c))).values
    axis = table.heart_axis
    known = axis.notna().values
    return {
        "long_qt": (has("LNGQT"), None),
        "first_degree_av_block": (has("1AVB"), None),
        "wide_qrs": (has("CLBBB", "CRBBB"), None),
        "left_axis_deviation": (axis.isin(["LAD", "ALAD"]).values, known),
        "right_axis_deviation": (axis.isin(["RAD", "ARAD"]).values, known),
        "low_voltage": (has("LVOLT"), None),
        "bradycardia": (has("SBRAD"), None),
        "tachycardia": (has("STACH"), None),
    }


def run_findings():
    """findings.csv: each textbook rule (twelve_lead.FLAGS) on fold 10 against the PTB-XL
    statement, applied to this package's measurements and, for comparison, to 12SL's."""
    X, table = _data()
    test = table.strat_fold.values == 10
    truth = _finding_truth(table[test], None)
    sl = _reference("12sl").reindex(X.index[test])
    ours = [tl.flags(row) for row in X[test].to_dict("records")]
    rows = []
    for name, (description, rule) in tl.FLAGS.items():
        t, known = truth[name]
        known = np.ones(len(t), bool) if known is None else known
        sources = {"this package": np.array([o[name] for o in ours])}
        if name != "low_voltage":
            with np.errstate(invalid="ignore"):
                ref = sl.to_dict("records")
                sources["12SL measurements"] = np.array([bool(rule(r)) if not any(
                    pd.isna(v) for v in r.values()) else False for r in ref])
        for source, f in sources.items():
            f, tt = f[known], t[known]
            tp = (f & tt).sum()
            rows.append({"finding": name, "rule": description, "measured_by": source,
                         "positives": int(tt.sum()), "recordings": int(known.sum()),
                         "se": tp / max(tt.sum(), 1), "sp": (~f & ~tt).sum() / max((~tt).sum(), 1),
                         "ppv": tp / max(f.sum(), 1)})
    print(pd.DataFrame(rows).round(3), flush=True)
    save_table(rows, "findings")


def run_age_sex():
    """age_sex.csv: age and sex estimated from the features, trained on folds 1-8, fold 10."""
    X, table = _data()
    fold = table.strat_fold.values
    age = table.age.where(table.age < 300).values.astype(float)   # ages of 300 mark people over 89
    male = (table.sex.values == 0).astype(int)                     # PTB-XL: 0 male, 1 female
    train, test = fold <= 8, fold == 10
    model = dg.AgeSex().fit(X.values[train], age[train], male[train])
    a, s = model.predict(X.values[test])
    keep = ~np.isnan(age[test])
    err = np.abs(a[keep] - age[test][keep])
    rows = [{"target": "age", "metric": "mean absolute error (years)", "value": err.mean(),
             "baseline": np.abs(np.nanmedian(age[train]) - age[test][keep]).mean(),
             "recordings": int(keep.sum())},
            {"target": "age", "metric": "correlation", "value": np.corrcoef(a[keep], age[test][keep])[0, 1],
             "baseline": 0.0, "recordings": int(keep.sum())},
            {"target": "sex", "metric": "AUROC", "value": roc_auc_score(male[test], s),
             "baseline": 0.5, "recordings": int(test.sum())}]
    print(rows, flush=True)
    save_table(rows, "age_sex")


STAGES = {"diagnosis": run_diagnosis, "intervals": run_intervals,
          "findings": run_findings, "age_sex": run_age_sex}
