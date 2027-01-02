"""Command line: ecg-classify train | predict | evaluate | diagnose | apnea | study.

    ecg-classify train --task aami4 --out model.joblib
    ecg-classify predict path/to/record --model model.joblib --out beats.csv
    ecg-classify evaluate path/to/record --model model.joblib   # vs its annotations
    ecg-classify diagnose path/to/12-lead-record                 # intervals, findings, conditions
    ecg-classify apnea path/to/overnight-record                  # apnea minutes per hour
    ecg-classify study              # every stage of the study, then the report and the site
    ecg-classify study models final report
"""
import argparse
import time

import numpy as np


def _read(path, lead, fs):
    """A WFDB record (path without extension) or a one-column CSV / .npy file."""
    if path.endswith((".csv", ".txt", ".npy")):
        if fs is None:
            raise SystemExit("--fs is needed for CSV and .npy files")
        signal = np.load(path) if path.endswith(".npy") else np.loadtxt(path, delimiter=",")
        return np.asarray(signal, dtype=float).ravel(), fs
    from .datasets import read_wfdb
    signal, fs, _, _ = read_wfdb(path, lead)
    return signal, fs


def train(args):
    from .classifier import train_default
    clf = train_default(args.task, args.model, args.features)
    clf.save(args.out)
    print(f"Trained {clf.model_name} [{clf.feature_set}] for '{clf.task}' on MIT-BIH DS1; "
          f"saved to {args.out}")


def predict(args):
    from .classifier import BeatClassifier
    clf = BeatClassifier.load(args.model)
    signal, fs = _read(args.record, args.lead, args.fs)
    result = clf.classify(signal, fs)
    print(result)
    if args.out:
        result.to_csv(args.out)
        print("Beat-by-beat labels written to", args.out)


def evaluate(args):
    """Compare the classifier with a record's reference annotations."""
    from .classifier import BeatClassifier, evaluate_recording
    from .datasets import read_wfdb
    from .evaluation import metrics
    clf = BeatClassifier.load(args.model)
    signal, fs, _, ann = read_wfdb(args.record, args.lead, args.annotator)
    truth, pred, missed, extra = evaluate_recording(clf, signal, fs, ann.sample, ann.symbol)
    found = len(truth)
    print(f"Beats: {found} matched, {missed} missed, {extra} extra detections "
          f"(150 ms window)")
    m = metrics(clf.task, truth, pred)
    print(f"{'class':<10}{'beats':>7}{'Se':>8}{'+P':>8}{'F1':>8}")
    for c in clf.classes:
        k = c.lower()
        print(f"{c:<10}{int((truth == c).sum()):>7}{m['se_' + k]:>8.3f}{m['ppv_' + k]:>8.3f}"
              f"{m['f1_' + k]:>8.3f}")
    print(f"macro F1 {m['macro_f1']:.3f}, balanced accuracy {m['balanced_accuracy']:.3f}")


def diagnose(args):
    """Measurements, textbook findings and, once the models are trained, condition probabilities."""
    import warnings

    import wfdb

    from .config import CACHE_DIR
    from .diagnosis import Diagnoser, descriptions
    from .diagnosis import diagnose as run
    from .twelve_lead import LEADS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = wfdb.rdrecord(args.record)
    names = [n.upper() for n in record.sig_name]
    order = [names.index(lead.upper()) for lead in LEADS]
    signal = record.p_signal[:, order]
    models = sorted((CACHE_DIR / "models").glob("diagnosis_*.joblib"))
    result = run(signal, record.fs)
    print("Measurements:", ", ".join(f"{k} {v}" for k, v in result["measurements"].items()))
    print("Findings:", ", ".join(result["findings"]) or "none")
    if not models:
        print("No diagnosis models yet: run `ecg-classify study diagnosis` once (downloads PTB-XL).")
    try:
        names = descriptions()
    except FileNotFoundError:
        names = {}
    for path in models:
        p = run(signal, record.fs, Diagnoser.load(path), top=args.top)["conditions"]
        print(f"{path.stem.split('_', 1)[1]}:")
        for code, value in p.items():
            print(f"  {value:5.2f}  {code:<10} {names.get(code, '')}")


def apnea(args):
    """Apnea minutes of an overnight single-lead ECG."""
    from joblib import load

    from .config import CACHE_DIR
    path = CACHE_DIR / "models" / "apnea.joblib"
    if not path.exists():
        raise SystemExit("No apnea model yet: run `ecg-classify study apnea` once (downloads Apnea-ECG).")
    signal, fs = _read(args.record, args.lead, args.fs)
    s = load(path).summary(signal, fs)
    print(f"{s['minutes']} minutes, {s['apnea_minutes']} with apnea "
          f"({s['apnea_minutes_per_hour']} apnea minutes per hour)")


def study(args):
    from .study.experiments import STAGES
    from .study.ptbxl import STAGES as PTBXL_STAGES
    from .study.report import make_report
    from .study.site import make_site
    from .study.sleep import STAGES as SLEEP_STAGES
    every = {**STAGES, **PTBXL_STAGES, **SLEEP_STAGES, "report": make_report, "site": make_site}
    for stage in args.stages or list(every):
        start = time.time()
        print(f"\n=== {stage} ===", flush=True)
        every[stage]()
        print(f"=== {stage} done in {(time.time() - start) / 60:.1f} min", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ecg-classify", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="train a classifier on MIT-BIH DS1 and save it")
    p.add_argument("--task", default="aami4", choices=["aami4", "binary"])
    p.add_argument("--model", help="model name, e.g. 'Random Forest' (default: per task)")
    p.add_argument("--features", help="feature set, e.g. rr+wavelet (default: per task)")
    p.add_argument("--out", default="model.joblib")
    p.set_defaults(func=train)

    p = sub.add_parser("predict", help="label every beat of a recording")
    p.add_argument("record", help="WFDB record path (no extension), or a .csv / .npy signal")
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--lead", help="WFDB signal name to use, e.g. MLII (default: first)")
    p.add_argument("--fs", type=float, help="sampling rate in Hz (CSV and .npy only)")
    p.add_argument("--out", help="write beat-by-beat labels to this CSV")
    p.set_defaults(func=predict)

    p = sub.add_parser("evaluate", help="score a recording against its reference annotations")
    p.add_argument("record", help="WFDB record path (no extension) with an annotation file")
    p.add_argument("--model", default="model.joblib")
    p.add_argument("--lead", help="WFDB signal name to use, e.g. MLII (default: first)")
    p.add_argument("--annotator", default="atr", help="annotation file extension (default: atr)")
    p.set_defaults(func=evaluate)

    p = sub.add_parser("diagnose", help="12-lead ECG: intervals, findings and conditions")
    p.add_argument("record", help="WFDB record path (no extension) with the 12 standard leads")
    p.add_argument("--top", type=int, default=5, help="conditions shown per group (default: 5)")
    p.set_defaults(func=diagnose)

    p = sub.add_parser("apnea", help="sleep apnea minutes of an overnight single-lead ECG")
    p.add_argument("record", help="WFDB record path (no extension), or a .csv / .npy signal")
    p.add_argument("--lead", help="WFDB signal name to use (default: first)")
    p.add_argument("--fs", type=float, help="sampling rate in Hz (CSV and .npy only)")
    p.set_defaults(func=apnea)

    p = sub.add_parser("study", help="run stages of the comparison study")
    p.add_argument("stages", nargs="*", help="datasets, models, external, tuning, protocols, "
                   "sources, final, detection, conditions, rhythm, diagnosis, intervals, "
                   "findings, age_sex, apnea, report, site (default: all)")
    p.set_defaults(func=study)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
