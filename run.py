"""Run the study.

    python run.py              # every stage, in order, then the report
    python run.py models       # one stage (datasets, models, tuning, protocols,
                               # sources, final, report)
"""
import sys
import time

from ecg.experiments import STAGES
from ecg.report import make_report

ALL = {**STAGES, "report": make_report}

if __name__ == "__main__":
    for stage in sys.argv[1:] or list(ALL):
        start = time.time()
        print(f"\n=== {stage} ===", flush=True)
        ALL[stage]()
        print(f"=== {stage} done in {(time.time() - start) / 60:.1f} min", flush=True)
