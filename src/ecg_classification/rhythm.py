"""Recording-level summaries built from the beat labels.

Paper section: Methods, Recording summary.

- Heart rate variability in the time domain, from normal-to-normal (NN)
  intervals, i.e. intervals whose two beats are both normal, as defined by the
  Task Force of the ESC and NASPE [taskforce1996]: SDNN (standard deviation of
  NN intervals), RMSSD (root mean square of successive NN differences) and
  pNN50 (share of successive NN differences above 50 ms). The Task Force
  recommends recordings of at least 5 minutes for these measures.
- Ectopic runs: consecutive beats of the same abnormal class, counted as single
  beats, pairs (2 in a row) and runs (3 or more in a row), with the longest run.
- Rhythm states, found with simple rules on the beat labels and RR intervals,
  named as in the rhythm annotations of the MIT-BIH Arrhythmia Database
  [moody2001]: ventricular bigeminy (normal and ventricular beats alternating,
  at least 3 pairs), ventricular trigeminy (two normal beats then a ventricular
  one, at least 3 times), ventricular tachycardia (3 or more ventricular beats
  in a row above 100 beats per minute), supraventricular tachyarrhythmia (3 or
  more supraventricular beats in a row above 100 per minute), and slow or fast
  heart rate (mean of 10 beats below 60 or above 100 per minute, the usual
  limits, for at least 10 beats). Atrial fibrillation comes from af.py.
"""
import numpy as np

NORMAL = {"N", "Normal"}


def nn_intervals(rr, labels):
    """RR intervals (s) whose beat and previous beat are both normal."""
    rr, labels = np.asarray(rr, dtype=float), np.asarray(labels)
    normal = np.isin(labels, list(NORMAL))
    both = normal[1:] & normal[:-1]
    return rr[1:][both]


def hrv(rr, labels):
    """Time-domain heart rate variability [taskforce1996], in milliseconds."""
    nn = nn_intervals(rr, labels) * 1000
    if len(nn) < 3:
        return {"nn_intervals": len(nn), "mean_nn_ms": np.nan, "sdnn_ms": np.nan,
                "rmssd_ms": np.nan, "pnn50_percent": np.nan}
    diff = np.diff(nn)
    return {"nn_intervals": len(nn), "mean_nn_ms": float(nn.mean()),
            "sdnn_ms": float(nn.std(ddof=1)), "rmssd_ms": float(np.sqrt(np.mean(diff ** 2))),
            "pnn50_percent": float(100 * np.mean(np.abs(diff) > 50))}


def runs(labels, cls):
    """Lengths of every run of consecutive beats labelled `cls`."""
    hit = np.concatenate([[0], (np.asarray(labels) == cls).astype(int), [0]])
    edges = np.flatnonzero(np.diff(hit))
    return edges[1::2] - edges[::2]


def ectopic_runs(labels, classes):
    """Single beats, pairs and runs of 3+ for each abnormal class."""
    out = {}
    for c in classes:
        if c in NORMAL:
            continue
        lengths = runs(labels, c)
        out[c] = {"single": int((lengths == 1).sum()), "pairs": int((lengths == 2).sum()),
                  "runs_3_or_more": int((lengths >= 3).sum()),
                  "longest": int(lengths.max()) if len(lengths) else 0}
    return out


STATES = {
    "bigeminy": "ventricular bigeminy",
    "trigeminy": "ventricular trigeminy",
    "vt": "ventricular tachycardia (3+ V beats above 100 bpm)",
    "svta": "supraventricular tachyarrhythmia (3+ S beats above 100 bpm)",
    "slow": "heart rate below 60 bpm",
    "fast": "heart rate above 100 bpm",
    "af": "atrial fibrillation",
}


def _pattern(labels, unit, repeats=3):
    """Beats covered by `unit` (e.g. "NV") repeated at least `repeats` times in a row."""
    flag = np.zeros(len(labels), bool)
    n, k = len(unit), 0
    text = "".join(labels)
    while k + n * repeats <= len(text):
        end = k
        while text[end:end + n] == unit:
            end += n
        if (end - k) // n >= repeats:
            flag[k:end] = True
            k = end
        else:
            k += 1
    return flag


def _fast_run(labels, rr, cls, rate=100):
    flag = np.zeros(len(labels), bool)
    hit = np.concatenate([[0], (labels == cls).astype(int), [0]])
    edges = np.flatnonzero(np.diff(hit))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= 3 and 60 / np.mean(rr[a:b]) > rate:
            flag[a:b] = True
    return flag


def _at_least(flag, n):
    """Keep only runs of at least `n` flagged beats."""
    out = flag.copy()
    for length, start in zip(*_runs_with_start(flag)):
        if length < n:
            out[start:start + length] = False
    return out


def _runs_with_start(flag):
    hit = np.concatenate([[0], np.asarray(flag).astype(int), [0]])
    edges = np.flatnonzero(np.diff(hit))
    return edges[1::2] - edges[::2], edges[::2]


def beat_states(labels, rr, af_probability=None):
    """For every beat, whether it belongs to each rhythm state (dict of bool arrays)."""
    labels = np.array(["V" if x == "V" else "S" if x == "S" else "N" if x in NORMAL or x in
                       ("LBBB", "RBBB") else "x" for x in labels])
    rr = np.asarray(rr, dtype=float)
    hr = 60 / np.convolve(rr, np.ones(10) / 10, mode="same") if len(rr) >= 10 else 60 / rr
    out = {"bigeminy": _pattern(labels, "NV"), "trigeminy": _pattern(labels, "NNV"),
           "vt": _fast_run(labels, rr, "V"), "svta": _fast_run(labels, rr, "S"),
           "slow": _at_least(hr < 60, 10), "fast": _at_least(hr > 100, 10)}
    if af_probability is not None:
        out["af"] = np.nan_to_num(af_probability) >= 0.5
    return out


def episodes(flag, time):
    """(start, end) times of every run of True in a per-beat flag."""
    hit = np.concatenate([[0], np.asarray(flag).astype(int), [0]])
    edges = np.flatnonzero(np.diff(hit))
    return [(float(time[a]), float(time[b - 1])) for a, b in zip(edges[::2], edges[1::2])]
