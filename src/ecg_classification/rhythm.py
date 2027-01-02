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
