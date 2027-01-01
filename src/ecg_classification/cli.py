"""Command line: ecg-classify train | predict | study.

    ecg-classify train --task aami4 --out model.joblib
    ecg-classify predict path/to/record --model model.joblib --out beats.csv
    ecg-classify study              # every stage of the study, then the report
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


def study(args):
    from .study.experiments import STAGES
    from .study.report import make_report
    every = {**STAGES, "report": make_report}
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

    p = sub.add_parser("study", help="run stages of the comparison study")
    p.add_argument("stages", nargs="*", help="datasets, models, external, tuning, protocols, "
                   "sources, final, detection, report (default: all)")
    p.set_defaults(func=study)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
