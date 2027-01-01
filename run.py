"""Run the study (same as `ecg-classify study`).

    python run.py              # every stage, in order, then the report
    python run.py models       # one stage (datasets, models, external, tuning,
                               # protocols, sources, final, detection, report)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))   # works without installing

from ecg_classification.cli import main  # noqa: E402

if __name__ == "__main__":
    main(["study", *sys.argv[1:]])
