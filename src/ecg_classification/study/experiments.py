"""The stages of the study. Each writes its table(s) to results/tables/.

1. datasets   - what each database contains
2. models     - every model x feature set: grouped CV on MIT-BIH DS1, test on DS2
3. external   - the same models (trained on DS1) on two other databases, INCART and SVDB
4. tuning     - small hyperparameter search for the 3 best configurations
5. protocols  - intra-patient vs inter-patient evaluation of the same models
6. sources    - which training databases generalise best to unseen databases
7. final      - bootstrap confidence intervals for the leaderboard on DS2
8. detection  - R-peak detection (Pan-Tompkins) on every database, and the full
                pipeline (detected beats, default classifier) on DS2
9. conditions - six beat classes with left and right bundle-branch block, DS1 -> DS2
10. rhythm    - atrial fibrillation (AF Database -> MIT-BIH) and rhythm states on DS2

Stages beyond single-lead beats live in ptbxl.py (diagnosis, intervals, findings,
age_sex: 12-lead ECGs of PTB-XL) and sleep.py (apnea, sleep_stages).

Choosing a model uses only the *validation score*: the mean of the primary metric
over three views that never touch DS2 - 5-fold CV on DS1 grouped by record, and
the external INCART and SVDB databases. DS2 (21 unseen MIT-BIH patients) is
used to report results, never to choose between them.
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold, StratifiedKFold

from ..beats import Beats
from ..classifier import capped, task_data
from ..config import CACHE_DIR, CV_FOLDS, RAW_DIR, RESULTS_DIR, SEED
from ..config import FS as FS_STUDY
from ..datasets import DATASETS, download, load_beats, mitdb_split, read_wfdb, records
from ..evaluation import bootstrap, metrics
from ..features import ALL_SETS, CNN_SET, build
from ..labels import CLASSES, PRIMARY_METRIC, STUDY_TASKS
from ..models import CNN, MODELS, fit, make_model, scores

TABLES = RESULTS_DIR / "tables"
PREDICTIONS = CACHE_DIR / "predictions"

# Small grids around the defaults (the defaults are always included).
GRIDS = {
    "Logistic Regression": {"C": [0.01, 0.1, 1.0, 10.0]},
    "Naive Bayes": {"var_smoothing": [1e-9, 1e-6, 1e-3]},
    "KNN": {"n_neighbors": [1, 5, 15, 31]},
    "Decision Tree": {"max_depth": [4, 8, 16], "min_samples_leaf": [1, 20]},
    "Random Forest": {"min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.3]},
    "Gradient Boosting": {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31, 63]},
    "SVM (RBF)": {"C": [0.1, 1.0, 10.0]},
    "MLP": {"hidden_layer_sizes": [(64,), (128, 64), (256, 128)], "alpha": [1e-4, 1e-2]},
    CNN: {"epochs": [10, 20, 40]},
    "LDA": {"shrinkage": ["auto", 0.0, 0.1, 0.5]},
}


# --- Building blocks ------------------------------------------------------------

def fit_predict(model_name, params, task, X_train, y_train, aami_train, X_test):
    """Train on (a capped copy of) the training set, then predict the test set."""
    keep = capped(aami_train)
    model = fit(make_model(model_name, **params), X_train[keep], y_train[keep])
    score = scores(model, X_test, CLASSES["binary"][1]) if task == "binary" else None
    return model.predict(X_test), score


def cross_validate(model_name, params, task, X, y, beats, grouped=True):
    """Out-of-fold predictions for every beat (grouped by record unless told otherwise)."""
    if grouped:
        splits = StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=SEED).split(
            X, beats.aami, beats.record)
    else:
        splits = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED).split(X, beats.aami)
    splits = list(splits)
    # Folds run in parallel; the CNN already uses every core on its own.
    results = Parallel(n_jobs=1 if model_name == CNN else CV_FOLDS)(
        delayed(fit_predict)(model_name, params, task, X[train], y[train],
                             beats.aami[train], X[test]) for train, test in splits)
    pred = np.empty(len(y), dtype=y.dtype)
    score = np.full(len(y), np.nan)
    for (_, test), (p, s) in zip(splits, results):
        pred[test] = p
        if s is not None:
            score[test] = s
    return pred, (score if task == "binary" else None)


def prediction_file(task, model_name, feature_set, tag="default"):
    return PREDICTIONS / f"{task}__{model_name}__{feature_set}__{tag}.npy"


def _ensure_prediction(path, task):
    """Recompute DS2 predictions of a default configuration if the cache lost them.

    `models` saves them, but a fresh clone has the table without the cache.
    """
    if not path.exists():
        _, model_name, feature_set, tag = path.stem.split("__")
        if tag != "default":
            raise FileNotFoundError(f"{path} is made by the tuning stage; run it first")
        train, test = mitdb_split()
        tr, y_tr = task_data(train, task)
        te, _ = task_data(test, task)
        blocks = ALL_SETS[feature_set]
        pred, _ = fit_predict(model_name, {}, task, build(tr, blocks)[0], y_tr, tr.aami,
                              build(te, blocks)[0])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, pred)
    return path


def save_table(rows, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.4f")
    return df


def read_table(name):
    path = TABLES / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


EXTERNAL = ["incartdb", "svdb"]


def validation_scores(task):
    """Per configuration: CV score, external scores and their mean (the validation score)."""
    metric = PRIMARY_METRIC[task]
    models, external = read_table("models"), read_table("external")
    cv = models[(models.task == task) & (models.stage == "cv")].set_index(["model", "feature_set"])
    ext = external[external.task == task].pivot_table(index=["model", "feature_set"],
                                                      columns="test", values=metric)
    df = cv[[metric]].rename(columns={metric: "cv"}).join(ext[EXTERNAL])
    df["validation"] = df[["cv", *EXTERNAL]].mean(1)
    return df.sort_values("validation", ascending=False)


def selected(task):
    """The final configuration for a task: best validation score after tuning."""
    tuning = read_table("tuning")
    row = tuning[tuning.task == task].sort_values("validation", ascending=False).iloc[0]
    return row.model, row.feature_set, json.loads(row.params)


# --- 1. Datasets ----------------------------------------------------------------

def run_datasets():
    rows = []
    for db, info in DATASETS.items():
        beats = load_beats(db)
        _, _, header, _ = read_wfdb(str(RAW_DIR / db / records(db)[0]))
        counts = pd.Series(beats.aami).value_counts()
        rows.append({
            "database": db, "name": info["name"], "records": len(np.unique(beats.record)),
            "native_fs_hz": header.fs, "leads": header.n_sig, "lead_used": info["lead"],
            **{c: int(counts.get(c, 0)) for c in "NSVFQ"}, "beats": len(beats),
            "abnormal_%": 100 * counts.drop(["N", "Q"], errors="ignore").sum()
            / counts.drop("Q", errors="ignore").sum(),
        })
    print(save_table(rows, "datasets").to_string(index=False))


# --- 2. Model x feature-set comparison ---------------------------------------------

def run_models():
    """Inter-patient comparison. Resumable: finished configurations are skipped."""
    done = read_table("models")
    rows = done.to_dict("records")
    train, test = mitdb_split()
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    for task in STUDY_TASKS:
        tr, y_tr = task_data(train, task)
        te, y_te = task_data(test, task)
        for feature_set, blocks in ALL_SETS.items():
            X_tr, X_te = build(tr, blocks)[0], build(te, blocks)[0]
            for model_name in [CNN] if feature_set == CNN_SET else MODELS:
                key = (task, feature_set, model_name)
                if not done.empty and key in set(zip(done.task, done.feature_set, done.model)):
                    continue
                print("models:", *key, flush=True)
                cv = metrics(task, y_tr, *cross_validate(model_name, {}, task, X_tr, y_tr, tr))
                pred, score = fit_predict(model_name, {}, task, X_tr, y_tr, tr.aami, X_te)
                np.save(prediction_file(task, model_name, feature_set), pred)
                test_m = metrics(task, y_te, pred, score)
                for stage, m in [("cv", cv), ("test", test_m)]:
                    rows.append({"task": task, "feature_set": feature_set, "model": model_name,
                                 "stage": stage, **m})
                save_table(rows, "models")


# --- 3. External validation -------------------------------------------------------

def run_external():
    """Every configuration trained on all of DS1, then tested on INCART and SVDB.

    These databases come from other patients, hospitals, leads and sampling rates,
    so they measure how well a configuration transfers. Resumable like `models`.
    """
    done = read_table("external")
    rows = done.to_dict("records")
    train, _ = mitdb_split()
    for task in STUDY_TASKS:
        tr, y_tr = task_data(train, task)
        targets = {db: task_data(load_beats(db), task) for db in EXTERNAL}
        for feature_set, blocks in ALL_SETS.items():
            X_tr = build(tr, blocks)[0]
            X_ext = {db: build(b, blocks)[0] for db, (b, _) in targets.items()}
            for model_name in [CNN] if feature_set == CNN_SET else MODELS:
                key = (task, feature_set, model_name)
                if not done.empty and key in set(zip(done.task, done.feature_set, done.model)):
                    continue
                print("external:", *key, flush=True)
                for db, pred in zip(EXTERNAL, fit_predict_many(
                        model_name, {}, task, X_tr, y_tr, tr.aami, [X_ext[db] for db in EXTERNAL])):
                    rows.append({"task": task, "feature_set": feature_set, "model": model_name,
                                 "test": db, **metrics(task, targets[db][1], *pred)})
                save_table(rows, "external")


def fit_predict_many(model_name, params, task, X_train, y_train, aami_train, X_tests):
    """Like fit_predict, but one trained model predicts several test sets."""
    keep = capped(aami_train)
    model = fit(make_model(model_name, **params), X_train[keep], y_train[keep])
    return [(model.predict(X), scores(model, X, CLASSES["binary"][1]) if task == "binary" else None)
            for X in X_tests]


# --- 4. Hyperparameter tuning ----------------------------------------------------

def run_tuning(top=3):
    """Grid search for the `top` configurations of each task, by validation score.

    Resumable: grid points already in tuning.csv are skipped.
    """
    train, test = mitdb_split()
    done = read_table("tuning")
    rows = done.to_dict("records")
    finished = set() if done.empty else set(zip(done.task, done.model, done.feature_set, done.params))
    for task in STUDY_TASKS:
        metric = PRIMARY_METRIC[task]
        best = validation_scores(task).head(top).reset_index()
        tr, y_tr = task_data(train, task)
        te, y_te = task_data(test, task)
        ext = {db: task_data(load_beats(db), task) for db in EXTERNAL}
        for model_name, feature_set in zip(best.model, best.feature_set):
            blocks = ALL_SETS[feature_set]
            X_tr = build(tr, blocks)[0]
            X_ext = [build(ext[db][0], blocks)[0] for db in EXTERNAL]
            for params in ParameterGrid(GRIDS[model_name]):
                if (task, model_name, feature_set, json.dumps(params)) in finished:
                    continue
                print("tuning:", task, model_name, feature_set, params, flush=True)
                row = {"task": task, "model": model_name, "feature_set": feature_set,
                       "params": json.dumps(params),
                       "cv": metrics(task, y_tr, *cross_validate(
                           model_name, params, task, X_tr, y_tr, tr))[metric]}
                preds = fit_predict_many(model_name, params, task, X_tr, y_tr, tr.aami, X_ext)
                for db, pred in zip(EXTERNAL, preds):
                    row[db] = metrics(task, ext[db][1], *pred)[metric]
                row["validation"] = np.mean([row["cv"], *(row[db] for db in EXTERNAL)])
                rows.append(row)
                save_table(rows, "tuning")

        # Refit the winner on all of DS1 and keep its DS2 predictions for the final stage.
        model_name, feature_set, params = selected(task)
        X_tr, X_te = build(tr, ALL_SETS[feature_set])[0], build(te, ALL_SETS[feature_set])[0]
        pred, _ = fit_predict(model_name, params, task, X_tr, y_tr, tr.aami, X_te)
        PREDICTIONS.mkdir(parents=True, exist_ok=True)
        np.save(prediction_file(task, model_name, feature_set, "tuned"), pred)


# --- 4. Evaluation protocol ------------------------------------------------------

def run_protocols():
    """Same models, two protocols: random beat split (intra) vs patient split (inter)."""
    models = read_table("models")
    train, test = mitdb_split()
    every = Beats.concat([train, test])
    rows = []
    for task in STUDY_TASKS:
        feature_set = selected(task)[1]
        data, y = task_data(every, task)
        for model_name in MODELS + [CNN]:
            fs = CNN_SET if model_name == CNN else feature_set
            print("protocols:", task, model_name, fs, flush=True)
            X = build(data, ALL_SETS[fs])[0]
            intra = metrics(task, y, *cross_validate(model_name, {}, task, X, y, data,
                                                     grouped=False))
            inter = models[(models.task == task) & (models.model == model_name)
                           & (models.feature_set == fs) & (models.stage == "test")].iloc[0]
            for protocol, m in [("intra-patient", intra), ("inter-patient", inter)]:
                rows.append({"task": task, "model": model_name, "feature_set": fs,
                             "protocol": protocol,
                             **{k: m[k] for k in intra}})
            save_table(rows, "protocols")


# --- 5. Data sources -------------------------------------------------------------

SOURCES = {
    "MITDB-DS1": ["mitdb-ds1"],
    "INCART": ["incartdb"],
    "SVDB": ["svdb"],
    "MITDB-DS1 + INCART": ["mitdb-ds1", "incartdb"],
    "MITDB-DS1 + SVDB": ["mitdb-ds1", "svdb"],
    "All three": ["mitdb-ds1", "incartdb", "svdb"],
}
TARGETS = {"MITDB-DS2": "mitdb-ds2", "INCART": "incartdb", "SVDB": "svdb"}


def run_sources():
    """Train the selected model on each source; test on each target database.

    When the target database is also a training source, its records are split
    into 5 record-grouped folds so that no test record is ever seen in training.
    """
    ds1, ds2 = mitdb_split()
    pool = {"mitdb-ds1": ds1, "mitdb-ds2": ds2,
            "incartdb": load_beats("incartdb"), "svdb": load_beats("svdb")}
    rows = []
    for task in STUDY_TASKS:
        model_name, feature_set, params = selected(task)
        blocks = ALL_SETS[feature_set]
        data = {k: task_data(v, task) for k, v in pool.items()}
        X = {k: build(b, blocks)[0] for k, (b, _) in data.items()}
        for source, parts in SOURCES.items():
            for target_name, target in TARGETS.items():
                print("sources:", task, source, "->", target_name, flush=True)
                # Training data from the other sources (may be empty).
                others = [p for p in parts if p != target]
                X_o = np.vstack([X[p] for p in others] + [X[target][:0]])
                y_o = np.concatenate([data[p][1] for p in others] + [data[target][1][:0]])
                a_o = np.concatenate([data[p][0].aami for p in others] + [data[target][0].aami[:0]])
                beats_t, y_t = data[target]
                if target in parts:   # cross-validate over the target's own records
                    pred = np.empty(len(y_t), dtype=y_t.dtype)
                    folds = StratifiedGroupKFold(CV_FOLDS, shuffle=True, random_state=SEED)
                    for tr, te in folds.split(X[target], beats_t.aami, beats_t.record):
                        pred[te], _ = fit_predict(
                            model_name, params, task, np.vstack([X_o, X[target][tr]]),
                            np.concatenate([y_o, y_t[tr]]),
                            np.concatenate([a_o, beats_t.aami[tr]]), X[target][te])
                else:
                    pred, _ = fit_predict(model_name, params, task, X_o, y_o, a_o, X[target])
                rows.append({"task": task, "model": model_name, "feature_set": feature_set,
                             "train": source, "test": target_name,
                             "evaluation": "record-grouped CV" if target in parts else "held-out database",
                             **metrics(task, y_t, pred)})
                save_table(rows, "sources")


# --- 6. Final leaderboard with confidence intervals --------------------------------

def run_final():
    """For each model, its best feature set (by validation score); then bootstrap CIs on DS2."""
    _, test = mitdb_split()
    rows, detail = [], []
    for task in STUDY_TASKS:
        metric = PRIMARY_METRIC[task]
        te, y_te = task_data(test, task)
        # Each model with the feature set that gives it the best validation score.
        best_sets = validation_scores(task).reset_index().groupby("model", sort=False).head(1)

        candidates = {f"{m} [{f}]": prediction_file(task, m, f)
                      for m, f in zip(best_sets.model, best_sets.feature_set)}
        candidates["v0 baseline: Logistic Regression [v0]"] = prediction_file(
            task, "Logistic Regression", "v0")
        model_name, feature_set, params = selected(task)
        final_label = f"{model_name} [{feature_set}] tuned"
        candidates[final_label] = prediction_file(task, model_name, feature_set, "tuned")
        preds = {label: np.load(_ensure_prediction(path, task)) for label, path in candidates.items()}

        for row in bootstrap(task, y_te, preds, te.record, metric):
            value = row.pop(metric)
            rows.append({"task": task, "metric": metric, "model": row.pop("model"),
                         "value": value, **row})
        # Every metric of the final model, each with its own CI.
        for m in metrics(task, y_te, preds[final_label]):
            ci = bootstrap(task, y_te, {final_label: preds[final_label]}, te.record, m)[0]
            detail.append({"task": task, "model": final_label, "params": json.dumps(params),
                           "metric": m, "value": ci[m], "ci_low": ci["ci_low"],
                           "ci_high": ci["ci_high"]})
    save_table(rows, "leaderboard")
    save_table(detail, "final_model")


# --- 8. Detection and the full pipeline ------------------------------------------

def run_detection():
    """How well are beats found without annotations, and what does that cost?

    detection.csv: Pan-Tompkins sensitivity and +P per database, against every
    annotated beat (150 ms matching window, AAMI EC57).
    pipeline.csv: the default BeatClassifier trained on DS1 annotations, run on
    the raw DS2 recordings with detected beats. Each detected beat paired with a
    reference beat is scored against that beat's class; missed beats and extra
    detections are counted separately.
    """
    from ..classifier import evaluate_recording, train_default
    from ..datasets import DS2, load_signal
    from ..detection import detect_r_peaks, detection_scores
    from ..labels import AAMI

    rows = []
    for db in DATASETS:
        load_beats(db)   # makes sure the database is downloaded
        total = {"tp": 0, "fn": 0, "fp": 0}
        for record_id in records(db):
            signal, samples, symbols = load_signal(db, record_id)
            s = detection_scores(samples[np.isin(symbols, list(AAMI))], detect_r_peaks(signal))
            for k in total:
                total[k] += s[k]
        tp, fn, fp = total["tp"], total["fn"], total["fp"]
        rows.append({"database": db, "records": len(records(db)), **total,
                     "se": tp / (tp + fn), "ppv": tp / (tp + fp)})
        print(rows[-1], flush=True)
    # The AF Database's beat annotations (.qrs) come from a detector and were not
    # checked beat by beat, so this row is a rough check on long AF recordings.
    download("afdb")
    total = {"tp": 0, "fn": 0, "fp": 0}
    used = [r for r in records("afdb") if (RAW_DIR / "afdb" / f"{r}.dat").exists()]
    for record_id in used:
        peaks, _, _, _, _ = _record_rr(str(RAW_DIR / "afdb" / record_id), None)
        _, fs, _, qrs = read_wfdb(str(RAW_DIR / "afdb" / record_id), None, "qrs")
        s = detection_scores(np.round(qrs.sample * FS_STUDY / fs).astype(int), peaks)
        for k in total:
            total[k] += s[k]
    tp, fn, fp = total["tp"], total["fn"], total["fp"]
    rows.append({"database": "afdb (unaudited beats)", "records": len(used), **total,
                 "se": tp / (tp + fn), "ppv": tp / (tp + fp)})
    print(rows[-1], flush=True)
    save_table(rows, "detection")

    rows = []
    for task in STUDY_TASKS:
        clf = train_default(task)
        y_true, y_pred, missed, extra = [], [], 0, 0
        for record_id in DS2:
            raw, fs, _, ann = read_wfdb(str(RAW_DIR / "mitdb" / record_id),
                                        DATASETS["mitdb"]["lead"], "atr")
            t, p, m, x = evaluate_recording(clf, raw, fs, ann.sample, ann.symbol)
            y_true.append(t), y_pred.append(p)
            missed, extra = missed + m, extra + x
        m = metrics(task, np.concatenate(y_true), np.concatenate(y_pred))
        rows.append({"task": task, "model": clf.model_name, "feature_set": clf.feature_set,
                     "beats": "detected", "missed_beats": missed, "extra_detections": extra, **m})
        # The same classifier on the annotated DS2 beats, for comparison.
        _, test = mitdb_split()
        te, y_te = task_data(test, task)
        rows.append({"task": task, "model": clf.model_name, "feature_set": clf.feature_set,
                     "beats": "annotated", "missed_beats": 0, "extra_detections": 0,
                     **metrics(task, y_te, clf.predict_beats(te))})
        print(rows[-2:], flush=True)
    save_table(rows, "pipeline")


# --- 9. More conditions: bundle-branch block beats ------------------------------------

CONDITION_MODELS = ["Logistic Regression", "Random Forest", "Gradient Boosting", "SVM (RBF)", "LDA"]
CONDITION_SETS = ["rr+amplitude", "rr+morphology", "rr+wavelet", "all", "rr+template",
                  "rr+amplitude+template"]


def run_conditions():
    """Six beat classes (N, LBBB, RBBB, S, V, F): grouped CV on DS1, test on DS2 [huang2014].

    Only MIT-BIH labels bundle-branch block beats, so there is no external test;
    the configuration is chosen by cross-validation on DS1 alone.
    """
    task = "bbb"
    train, test = mitdb_split()
    tr, y_tr = task_data(train, task)
    te, y_te = task_data(test, task)
    rows = []
    for feature_set in CONDITION_SETS:
        X_tr, X_te = build(tr, ALL_SETS[feature_set])[0], build(te, ALL_SETS[feature_set])[0]
        for model_name in CONDITION_MODELS:
            print("conditions:", model_name, feature_set, flush=True)
            cv = metrics(task, y_tr, *cross_validate(model_name, {}, task, X_tr, y_tr, tr))
            pred, _ = fit_predict(model_name, {}, task, X_tr, y_tr, tr.aami, X_te)
            for stage, m in [("cv", cv), ("test", metrics(task, y_te, pred))]:
                rows.append({"task": task, "feature_set": feature_set, "model": model_name,
                             "stage": stage, **m})
            save_table(rows, "conditions")


# --- 10. Rhythm: atrial fibrillation and rhythm states ----------------------------------

AF_RHYTHMS = {"(AFIB"}


def _rhythm_per_beat(ann_sample, ann_aux, beat_samples):
    """The rhythm label in force at each beat, from rhythm annotations like "(AFIB"."""
    marks = [(s, a.strip("\x00")) for s, a in zip(ann_sample, ann_aux) if a.startswith("(")]
    if not marks:
        return np.full(len(beat_samples), "(N")
    at = np.array([m[0] for m in marks])
    names = np.array([m[1] for m in marks])
    idx = np.searchsorted(at, beat_samples, side="right") - 1
    return np.where(idx >= 0, names[np.maximum(idx, 0)], "(N")


def _af_windows(rr, wave, rhythm):
    from ..af import STEP, WINDOW, windows
    starts, X = windows(rr, wave)
    y = np.array([np.isin(rhythm[s:s + WINDOW], list(AF_RHYTHMS)).mean() >= 0.5 for s in starts])
    return X, y.astype(int), starts, WINDOW, STEP


def _record_rr(path, lead):
    """Detected beats of a raw record: (beat samples at FS, RR intervals, annotations)."""
    from ..config import FS
    from ..detection import detect_r_peaks
    from ..preprocessing import preprocess
    raw, fs, _, ann = read_wfdb(path, lead, "atr")
    peaks = detect_r_peaks(preprocess(raw, fs))
    rr = np.diff(peaks, prepend=peaks[0] - int(0.8 * FS)) / FS
    return peaks, rr, np.round(ann.sample * FS / fs).astype(int), np.array(ann.aux_note), ann


def _record_beats(path, lead):
    """Detected, segmented beats of a raw record and its rhythm label per beat."""
    from ..beats import segment
    from ..detection import detect_r_peaks
    from ..preprocessing import preprocess
    raw, fs, _, ann = read_wfdb(path, lead, "atr")
    ecg = preprocess(raw, fs)
    beats = segment(ecg, detect_r_peaks(ecg))
    ann_s = np.round(ann.sample * FS_STUDY / fs).astype(int)
    rhythm = _rhythm_per_beat(ann_s, np.array(ann.aux_note), beats.position)
    return beats, rhythm, ann, fs


def _binary_scores(y, p):
    from sklearn.metrics import roc_auc_score
    pred = p >= 0.5
    tp, fn = (pred & (y == 1)).sum(), (~pred & (y == 1)).sum()
    fp, tn = (pred & (y == 0)).sum(), (~pred & (y == 0)).sum()
    return {"windows": len(y), "af_windows": int(y.sum()), "se": tp / max(tp + fn, 1),
            "sp": tn / max(tn + fp, 1), "ppv": tp / max(tp + fp, 1),
            "auroc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan}


def run_rhythm():
    """AF detection (af.py) and rhythm states (rhythm.py) against rhythm annotations.

    af.csv: trained on the MIT-BIH AF Database (record-grouped 5-fold CV), then
    the detector fitted on all of it is tested on the DS2 records of the MIT-BIH
    Arrhythmia Database; the fitted detector is saved with the package.
    states.csv: on the 21 DS2 records, each rule-based state against the
    reference rhythm annotation, from the beat labels of the default 4-class
    classifier (trained on DS1) and, for comparison, from the reference labels.
    """
    from sklearn.model_selection import GroupKFold

    from ..af import AFDetector
    from ..classifier import train_default
    from ..datasets import DS2
    from ..detection import match_beats
    from ..labels import AAMI
    from ..rhythm import beat_states

    # AF: MIT-BIH AF Database, lead 1, detected beats.
    download("afdb")
    X, y, groups = [], [], []
    for record_id in records("afdb"):
        if not (RAW_DIR / "afdb" / f"{record_id}.dat").exists():
            continue   # two records have annotations only
        beats, rhythm, _, _ = _record_beats(str(RAW_DIR / "afdb" / record_id), None)
        Xr, yr, *_ = _af_windows(beats.pre_rr, beats.wave, rhythm)
        X.append(Xr), y.append(yr), groups.append(np.full(len(yr), record_id))
        print("rhythm: afdb", record_id, len(yr), "windows", int(yr.sum()), "AF", flush=True)
    X, y, groups = np.vstack(X), np.concatenate(y), np.concatenate(groups)
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(CV_FOLDS).split(X, y, groups):
        oof[te] = AFDetector().fit(X[tr], y[tr]).predict_proba(X[te])
    rows = [{"train": "afdb", "test": "afdb (record-grouped CV)",
             "records": len(np.unique(groups)), **_binary_scores(y, oof)}]
    detector = AFDetector().fit(X, y)
    detector.save()

    # MIT-BIH, as the package runs it: beat labels from the 4-class classifier
    # trained on DS1, with and without the beats next to ventricular beats.
    from ..af import without_ventricular
    clf = train_default("aami4")
    for name, ids, drop_v in [("mitdb DS2, all beats", DS2, False),
                              ("mitdb DS2, ventricular beats left out", DS2, True)]:
        Xd, yd = [], []
        for record_id in ids:
            beats, rhythm, _, _ = _record_beats(str(RAW_DIR / "mitdb" / record_id), "MLII")
            keep = (without_ventricular(clf.predict_beats(beats)) if drop_v
                    else np.ones(len(beats), bool))
            Xr, yr, *_ = _af_windows(beats.pre_rr[keep], beats.wave[keep], rhythm[keep])
            Xd.append(Xr), yd.append(yr)
        rows.append({"train": "afdb", "test": name, "records": len(ids),
                     **_binary_scores(np.concatenate(yd), detector.predict_proba(np.vstack(Xd)))})
    print(rows, flush=True)
    save_table(rows, "af")

    # Rhythm states on DS2, per beat, against the reference rhythm annotations.
    reference_state = {"bigeminy": {"(B"}, "trigeminy": {"(T"}, "vt": {"(VT"},
                       "svta": {"(SVTA"}, "af": AF_RHYTHMS}
    found = {src: {k: [] for k in reference_state} for src in ["predicted", "reference"]}
    truth = {k: [] for k in reference_state}
    for record_id in DS2:
        raw, fs, _, ann = read_wfdb(str(RAW_DIR / "mitdb" / record_id), "MLII", "atr")
        result = clf.classify(raw, fs)
        beats_at = np.round(result.time * FS_STUDY).astype(int)
        ann_s = np.round(ann.sample * FS_STUDY / fs).astype(int)
        symbols = np.array(ann.symbol)
        is_beat = np.isin(symbols, list(AAMI))
        pairs, _, _ = match_beats(ann_s[is_beat], beats_at)
        ref_labels = np.array([AAMI[s] for s in symbols[is_beat]])[pairs[:, 0]]
        rhythm = _rhythm_per_beat(ann_s, np.array(ann.aux_note), beats_at[pairs[:, 1]])
        rr = result.rr[pairs[:, 1]]
        af_p = None if result.af_probability is None else result.af_probability[pairs[:, 1]]
        for src, labels in [("predicted", result.label[pairs[:, 1]]), ("reference", ref_labels)]:
            st = beat_states(labels, rr, af_p)
            for k in reference_state:
                found[src][k].append(st[k])
        for k, names in reference_state.items():
            truth[k].append(np.isin(rhythm, list(names)))
    rows = []
    for k in reference_state:
        t = np.concatenate(truth[k])
        for src in ["predicted", "reference"]:
            f = np.concatenate(found[src][k])
            tp = (f & t).sum()
            rows.append({"state": k, "beat_labels": src, "reference_beats": int(t.sum()),
                         "flagged_beats": int(f.sum()), "se": tp / max(t.sum(), 1),
                         "ppv": tp / max(f.sum(), 1)})
    print(rows, flush=True)
    save_table(rows, "states")


STAGES = {"datasets": run_datasets, "models": run_models, "external": run_external,
          "tuning": run_tuning,
          "protocols": run_protocols, "sources": run_sources, "final": run_final,
          "detection": run_detection, "conditions": run_conditions,
          "rhythm": run_rhythm}
