"""Every fixed choice of the method, in one place.

Keys in square brackets, such as [pan1985], are entries of docs/references.bib;
REFERENCES.md says which step of the method each one supports.
"""
import os
from pathlib import Path

# Where downloads, caches and results go. By default the current directory, so
# running from the repository root keeps everything where it was before.
DATA_DIR = Path(os.environ.get("ECG_DATA_DIR", "data"))
RAW_DIR = DATA_DIR / "raw"          # PhysioNet downloads (git-ignored)
CACHE_DIR = DATA_DIR / "cache"      # extracted beats and predictions (git-ignored)
RESULTS_DIR = Path(os.environ.get("ECG_RESULTS_DIR", "results"))

SEED = 42

# --- Preprocessing (preprocessing.py) --------------------------------------------
FS = 360                 # every recording is resampled to the MIT-BIH rate [moody2001]
BANDPASS = (0.5, 40.0)   # Hz, zero-phase Butterworth band-pass [butterworth1930] (as in v0)
FILTER_ORDER = 3

# --- Beat segmentation (beats.py) --------------------------------------------------
BEFORE, AFTER = 0.20, 0.40   # seconds kept around each R peak (as in v0): 216 samples
PEAK_SEARCH = 0.05           # seconds around a beat position searched for the R peak
LOCAL_RR_BEATS = 10          # beats in the local RR average [dechazal2004]

# --- R-peak detection (detection.py) [pan1985] --------------------------------------
QRS_BAND = (5.0, 15.0)       # Hz, pass band that keeps most QRS energy
INTEGRATION_WINDOW = 0.150   # s, moving-window integration
REFRACTORY = 0.200           # s, no second beat within this time
T_WAVE_WINDOW = 0.360        # s, a candidate this soon after a beat may be a T wave
MATCH_TOLERANCE = 0.150      # s, a detection within this of a reference beat is correct [aami-ec57]

# --- Training (models.py, classifier.py) ----------------------------------------------
MAX_TRAIN_PER_CLASS = 20_000   # caps the majority class to keep training fast
CV_FOLDS = 5                   # record-grouped folds inside the training set
N_BOOTSTRAP = 1000             # record-level bootstrap for confidence intervals [field2007]
