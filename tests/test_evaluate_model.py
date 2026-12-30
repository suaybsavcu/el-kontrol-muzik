"""evaluate_model.py testleri (sentetik CSV ve küçük k-NN; kamera gerekmez)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("sklearn")
joblib = pytest.importorskip("joblib")

from evaluate_model import bootstrap_ci, evaluate_saved_model, main, top_confusions  # noqa: E402
from train_classifier import load_dataset, refit_on_all  # noqa: E402
from tests.test_train_classifier import _write_clustered_csv  # noqa: E402


def _model(tmp_path, labels=(0, 2, 5)):
    train_csv = tmp_path / "egitim.csv"
    _write_clustered_csv(train_csv, labels=labels, seed=0)
    X, y = load_dataset(str(train_csv))
    return refit_on_all(X, y, k=3)


def test_saved_model_scores_well_on_new_recording_of_same_clusters(tmp_path):
    model = _model(tmp_path)
    test_csv = tmp_path / "yeni.csv"
    _write_clustered_csv(test_csv, seed=1)
    X, y = load_dataset(str(test_csv))
    metrics = evaluate_saved_model(model, X, y)
    assert metrics["n"] == 60 and metrics["accuracy"] == 1.0
    assert metrics["confusion_matrix"] == [[20, 0, 0], [0, 20, 0], [0, 0, 20]]
    assert metrics["unseen_labels"] == []


def test_labels_the_model_never_saw_are_reported(tmp_path):
    model = _model(tmp_path, labels=(0, 2))
    test_csv = tmp_path / "yeni.csv"
    _write_clustered_csv(test_csv, labels=(0, 2, 5), seed=1)
    X, y = load_dataset(str(test_csv))
    metrics = evaluate_saved_model(model, X, y)
    assert metrics["unseen_labels"] == [5]
    assert metrics["labels"] == [0, 2, 5]
    assert metrics["per_class"]["5"]["recall"] == 0.0


def test_min_proba_reports_coverage(tmp_path):
    model = _model(tmp_path)
    test_csv = tmp_path / "yeni.csv"
    _write_clustered_csv(test_csv, seed=1)
    X, y = load_dataset(str(test_csv))
    mp = evaluate_saved_model(model, X, y, min_proba=1.0)["min_proba"]
    assert mp["coverage"] == 1.0 and mp["accuracy_accepted"] == 1.0


def test_cli_writes_metrics_json(tmp_path, capsys):
    model_path = tmp_path / "model.joblib"
    joblib.dump(_model(tmp_path), model_path)
    test_csv = tmp_path / "yeni.csv"
    _write_clustered_csv(test_csv, seed=2)
    out = tmp_path / "dis_test.json"
    main(["--model", str(model_path), "--data", str(test_csv), "--metrics-json", str(out)])
    assert "accuracy: 1.0000" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["n"] == 60


def test_cli_rejects_invalid_min_proba(tmp_path):
    with pytest.raises(SystemExit):
        main(["--model", "m.joblib", "--data", "d.csv", "--min-proba", "1.5"])


def test_top_confusions_ranks_off_diagonal_cells():
    cm = [[8, 2, 0],
          [0, 5, 5],
          [1, 0, 9]]
    rows = top_confusions(cm, [0, 2, 5], n=2)
    assert rows == [{"true": 2, "pred": 5, "count": 5, "rate": 0.5},
                    {"true": 0, "pred": 2, "count": 2, "rate": 0.2}]
    assert top_confusions([[3, 0], [0, 4]], [0, 1]) == []
    with pytest.raises(ValueError):
        top_confusions(cm, [0, 2, 5], n=-1)


def test_perfect_model_reports_no_confusions(tmp_path):
    model = _model(tmp_path)
    test_csv = tmp_path / "yeni.csv"
    _write_clustered_csv(test_csv, seed=1)
    X, y = load_dataset(str(test_csv))
    assert evaluate_saved_model(model, X, y)["top_confusions"] == []


def test_bootstrap_ci_brackets_point_estimate_and_is_reproducible():
    y_true = [0, 0, 0, 0, 2, 2, 2, 2, 5, 5] * 3
    y_pred = [0, 0, 0, 2, 2, 2, 2, 5, 5, 5] * 3
    ci = bootstrap_ci(y_true, y_pred, n_boot=300, seed=1)
    lo, hi = ci["accuracy"]
    assert ci["n_boot"] == 300
    assert 0.0 <= lo <= 0.8 <= hi <= 1.0
    assert ci["macro_f1"][0] <= ci["macro_f1"][1]
    assert ci == bootstrap_ci(y_true, y_pred, n_boot=300, seed=1)


def test_bootstrap_ci_is_a_point_when_predictions_are_perfect():
    ci = bootstrap_ci([0, 2, 5, 5], [0, 2, 5, 5], n_boot=50)
    assert ci["accuracy"] == [1.0, 1.0] and ci["macro_f1"] == [1.0, 1.0]


@pytest.mark.parametrize("args", [([0], [0], 0), ([], [], 10), ([0, 1], [0], 10)])
def test_bootstrap_ci_rejects_bad_input(args):
    with pytest.raises(ValueError):
        bootstrap_ci(*args[:2], n_boot=args[2])


def test_cli_bootstrap_writes_interval_to_json(tmp_path, capsys):
    model_path = tmp_path / "model.joblib"
    joblib.dump(_model(tmp_path), model_path)
    test_csv = tmp_path / "yeni.csv"
    _write_clustered_csv(test_csv, seed=1)
    out = tmp_path / "m.json"
    main(["--model", str(model_path), "--data", str(test_csv), "--bootstrap", "100",
          "--metrics-json", str(out)])
    assert "bootstrap aralığı" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["bootstrap"]["n_boot"] == 100
