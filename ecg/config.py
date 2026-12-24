"""Every fixed choice of the study, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"          # PhysioNet downloads (git-ignored)
CACHE_DIR = ROOT / "data" / "cache"      # extracted beats (git-ignored)
RESULTS_DIR = ROOT / "results"           # tables, figures and report (committed)

SEED = 42

# --- Signal processing -------------------------------------------------------
FS = 360                 # every recording is resampled to the MIT-BIH rate
BANDPASS = (0.5, 40.0)   # Hz, 3rd-order zero-phase Butterworth (as in v0)
BEFORE, AFTER = 0.20, 0.40   # seconds kept around each R peak (as in v0)
PEAK_SEARCH = 0.05       # seconds around the annotation searched for the R peak
LOCAL_RR_BEATS = 10      # beats used for the local RR average

# --- Datasets ----------------------------------------------------------------
# All three are PhysioNet databases with beat-by-beat cardiologist annotations.
DATASETS = {
    "mitdb": {
        "name": "MIT-BIH Arrhythmia",
        "lead": "MLII",
        "url": "https://physionet.org/content/mitdb/1.0.0/",
    },
    "incartdb": {
        "name": "St Petersburg INCART 12-lead",
        "lead": "II",
        "url": "https://physionet.org/content/incartdb/1.0.0/",
    },
    "svdb": {
        "name": "MIT-BIH Supraventricular",
        "lead": "ECG1",
        "url": "https://physionet.org/content/svdb/1.0.0/",
    },
}

# Inter-patient split of de Chazal et al. (2004). As in v0, record 202 is moved
# from DS2 to DS1 because records 201 and 202 come from the same subject; this
# makes the two sets fully subject-disjoint. Paced records (102, 104, 107, 217)
# are excluded, as recommended by the AAMI EC57 standard.
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "202", "203", "205", "207", "208", "209", "215",
       "220", "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "210",
       "212", "213", "214", "219", "221", "222", "228", "231", "232", "233",
       "234"]

# --- Labels ------------------------------------------------------------------
# Annotation symbol -> AAMI EC57 class. Symbols not listed here are not beats.
# B, n and r do not appear in MIT-BIH but do in INCART/SVDB; they are mapped to
# their usual AAMI class (bundle-branch block -> N, escape -> S, R-on-T -> V).
AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N", "B": "N",
    "A": "S", "a": "S", "J": "S", "S": "S", "n": "S",
    "V": "V", "E": "V", "r": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q", "?": "Q",
}

# Two classification goals. Q (paced / unclassifiable) beats are excluded from
# both, following common practice for the AAMI protocol.
TASKS = {
    "binary": {"N": "Normal", "S": "Abnormal", "V": "Abnormal", "F": "Abnormal"},
    "aami4": {"N": "N", "S": "S", "V": "V", "F": "F"},
}
CLASSES = {"binary": ["Normal", "Abnormal"], "aami4": ["N", "S", "V", "F"]}
# Metric used to rank models for each goal.
PRIMARY_METRIC = {"binary": "f1_abnormal", "aami4": "macro_f1"}

# --- Training ----------------------------------------------------------------
MAX_TRAIN_PER_CLASS = 20_000   # caps the majority class to keep training fast
CV_FOLDS = 5                   # record-grouped folds inside the training set
N_BOOTSTRAP = 1000             # record-level bootstrap for confidence intervals
