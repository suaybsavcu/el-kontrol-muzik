"""train_classifier.py için birim testleri (sentetik CSV; kamera / mediapipe gerekmez)."""
import csv
import json
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("sklearn")

from gesture import CSV_BASLIK, OZELLIK_SAYISI  # noqa: E402
from train_classifier import format_confusion_matrix, load_dataset, main, train_and_evaluate  # noqa: E402


def _write_clustered_csv(path, per_class=20, labels=(0, 2, 5), noise=0.02, seed=0):
    """Her etiket için ayrı bir merkez etrafında küçük gürültülü örnekler üretir."""
    rng = random.Random(seed)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_BASLIK)
        for label in labels:
            center = [((i * 7 + label * 13) % 11) / 10 - 0.5 for i in range(OZELLIK_SAYISI)]
            for _ in range(per_class):
                w.writerow([label] + [c + rng.gauss(0, noise) for c in center])


def test_load_dataset_reads_features_and_labels(tmp_path):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path, per_class=3)
    X, y = load_dataset(str(path))
    assert len(X) == len(y) == 9
    assert all(len(row) == OZELLIK_SAYISI for row in X)
    assert sorted(set(y)) == [0, 2, 5]


def test_load_dataset_rejects_bad_header_and_rows(tmp_path):
    bad_header = tmp_path / "a.csv"
    bad_header.write_text("label,x0\n1,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(str(bad_header))

    short_row = tmp_path / "b.csv"
    short_row.write_text(",".join(CSV_BASLIK) + "\n1,0.5,0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sütun"):
        load_dataset(str(short_row))

    empty = tmp_path / "c.csv"
    empty.write_text(",".join(CSV_BASLIK) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="örnek yok"):
        load_dataset(str(empty))


def test_train_and_evaluate_separates_clean_clusters(tmp_path):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path)
    X, y = load_dataset(str(path))
    _, m = train_and_evaluate(X, y, k=3, test_size=0.25)
    assert m["n_train"] + m["n_test"] == 60
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["labels"] == [0, 2, 5]
    assert sum(map(sum, m["confusion_matrix"])) == m["n_test"]


def test_train_and_evaluate_requires_enough_samples_per_class():
    X = [[0.0] * OZELLIK_SAYISI] * 3
    with pytest.raises(ValueError, match="iki farklı"):
        train_and_evaluate(X, [1, 1, 1])
    with pytest.raises(ValueError, match="en az 2"):
        train_and_evaluate(X, [1, 1, 2])


def test_format_confusion_matrix():
    text = format_confusion_matrix([[3, 1], [0, 4]], [0, 5])
    assert text.splitlines()[1].split() == ["0", "3", "1"]


def test_cli_writes_metrics_and_model(tmp_path, capsys):
    pytest.importorskip("joblib")
    data, metrics_path, model_path = tmp_path / "veri.csv", tmp_path / "m.json", tmp_path / "model.joblib"
    _write_clustered_csv(data)
    main(["--data", str(data), "--k", "3", "--metrics-json", str(metrics_path), "--model-out", str(model_path)])
    assert "accuracy" in capsys.readouterr().out
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["accuracy"] == pytest.approx(1.0)
    assert model_path.exists()
