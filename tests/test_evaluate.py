import pandas as pd

from src.evaluate import bootstrap_macro_f1, confusion_counts, errors_by_type


def test_confusion_counts_adds_columns():
    table = pd.DataFrame({"label": ["a", "a", "b"], "p1": ["a", "b", "b"], "p2": ["a", "a", "a"]})
    m = confusion_counts(table, ["p1", "p2"], ["a", "b"])
    # rows = true, columns = predicted; 3 reports x 2 columns = 6 predictions
    assert m.tolist() == [[3, 1], [1, 1]]


def test_bootstrap_identical_and_perfect_models():
    y = ["a", "b", "c"] * 10
    r = bootstrap_macro_f1(y, {"x": y, "y": y}, n=50, seed=0)
    assert r["x"]["ci95"] == [1.0, 1.0]
    # same predictions: the difference is exactly 0 on every resampled test set
    assert r["y_minus_x"] == {"mean": 0.0, "ci95": [0.0, 0.0], "share_b_better": 0.0}


def test_bootstrap_is_reproducible():
    y = ["a", "b"] * 20
    pred = ["a", "a"] * 20
    assert bootstrap_macro_f1(y, {"x": pred}, n=30, seed=1) == bootstrap_macro_f1(y, {"x": pred}, n=30, seed=1)


def test_errors_by_type():
    table = pd.DataFrame({
        "label": ["a", "a", "b", "b"],
        "operative": [True, True, False, False],
        "p": ["a", "a", "a", "b"],
    })
    e = errors_by_type(table, ["p"])
    assert e["operative"]["errors"] == 0
    assert e["non_operative"]["errors"] == 1
    assert e["non_operative"]["error_rate"] == 0.5
    assert e["non_operative"]["errors_go_to"] == {"a": 1}
