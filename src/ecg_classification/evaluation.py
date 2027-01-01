"""Metrics and record-level bootstrap confidence intervals.

Paper section: Methods, Evaluation.

Sensitivity (Se) and positive predictive value (+P) per class are the measures
of the AAMI EC57 standard [aami-ec57], as reported by de Chazal et al.
[dechazal2004]. Models are compared on patients never seen in training (the
inter-patient protocol); Luz et al. [luz2016] review why intra-patient splits
overstate results.

Metric names
- accuracy, balanced_accuracy (mean sensitivity over classes), macro_f1
- se_<class>  sensitivity (recall), ppv_<class> positive predictive value (precision),
  f1_<class>  F1-score, for every class (e.g. se_v, ppv_abnormal)
- binary only: specificity, auroc, auprc (from continuous scores)

Beats from one patient are not independent, so confidence intervals resample
whole records rather than single beats (a cluster bootstrap [field2007]).
"""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from .config import N_BOOTSTRAP, SEED
from .labels import CLASSES


def from_confusion(cm, task):
    """Metrics from a confusion matrix (rows = true class, columns = predicted class)."""
    tp = np.diag(cm).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.nan_to_num(tp / cm.sum(1))
        ppv = np.nan_to_num(tp / cm.sum(0))
        f1 = np.nan_to_num(2 * se * ppv / (se + ppv))
    out = {"accuracy": tp.sum() / cm.sum(), "balanced_accuracy": se.mean(), "macro_f1": f1.mean()}
    for i, c in enumerate(CLASSES[task]):
        c = c.lower()
        out.update({f"se_{c}": se[i], f"ppv_{c}": ppv[i], f"f1_{c}": f1[i]})
    if task == "binary":
        out["specificity"] = se[0]
    return out


def metrics(task, y_true, y_pred, y_score=None):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES[task])
    out = from_confusion(cm, task)
    if task == "binary" and y_score is not None:
        positive = np.asarray(y_true) == CLASSES["binary"][1]
        out["auroc"] = roc_auc_score(positive, y_score)
        out["auprc"] = average_precision_score(positive, y_score)
    return out


def bootstrap(task, y_true, predictions, groups, metric, n=N_BOOTSTRAP, seed=SEED):
    """95% CIs for several models on the same test set, resampling records.

    `predictions` maps model name -> predicted labels. The same resamples are used
    for every model, so the share of resamples in which a model beats the best one
    is a paired, one-sided bootstrap p-value for "the best model is better".
    """
    labels = CLASSES[task]
    records = np.unique(groups)
    per_record = {name: np.stack([confusion_matrix(y_true[groups == r], pred[groups == r],
                                                   labels=labels) for r in records])
                  for name, pred in predictions.items()}
    draws = np.random.default_rng(seed).integers(0, len(records), (n, len(records)))
    values = {name: np.array([from_confusion(cms[d].sum(0), task)[metric] for d in draws])
              for name, cms in per_record.items()}

    point = {name: from_confusion(cms.sum(0), task)[metric] for name, cms in per_record.items()}
    best = max(point, key=point.get)
    return [{"model": name, metric: point[name],
             "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5),
             "p_vs_best": np.nan if name == best else np.mean(v >= values[best])}
            for name, v in values.items()]
