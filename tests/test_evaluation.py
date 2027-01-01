import numpy as np

from ecg_classification.evaluation import bootstrap, from_confusion, metrics


def test_metrics_from_a_known_confusion_matrix():
    cm = np.array([[90, 10], [5, 15]])              # rows true Normal/Abnormal
    m = from_confusion(cm, "binary")
    assert np.isclose(m["se_abnormal"], 15 / 20)
    assert np.isclose(m["ppv_abnormal"], 15 / 25)
    assert np.isclose(m["specificity"], 0.9)
    assert np.isclose(m["accuracy"], 105 / 120)


def test_four_class_metrics_have_every_class():
    y = np.array(list("NNNSVF"))
    m = metrics("aami4", y, y)
    assert m["macro_f1"] == 1.0
    assert all(m[f"f1_{c}"] == 1.0 for c in "nsvf")


def test_record_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    y = rng.choice(["Normal", "Abnormal"], 2000, p=[0.8, 0.2])
    pred = np.where(rng.random(2000) < 0.9, y, "Normal")
    groups = np.repeat(np.arange(20), 100)
    row = bootstrap("binary", y, {"m": pred}, groups, "f1_abnormal", n=200)[0]
    assert row["ci_low"] <= row["f1_abnormal"] <= row["ci_high"]
