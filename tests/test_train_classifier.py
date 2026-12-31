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
from train_classifier import format_confusion_matrix, format_per_class_report, format_proba_sweep, load_dataset, main, proba_threshold_sweep, refit_on_all, segment_groups, select_k, train_and_evaluate  # noqa: E402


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


def test_select_k_returns_scores_and_prefers_small_k_on_ties(tmp_path):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path, per_class=10)
    X, y = load_dataset(str(path))
    best, scores = select_k(X, y, [5, 1, 3])
    assert sorted(scores) == [1, 3, 5]
    assert all(0.0 <= v <= 1.0 for v in scores.values())
    # Ayrık kümelerde tüm k'lar 1.0 alır; eşitlikte en küçük k seçilir.
    assert best == 1


def test_select_k_skips_candidates_larger_than_fold(tmp_path):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path, per_class=4)
    X, y = load_dataset(str(path))
    _, scores = select_k(X, y, [1, 50])
    assert list(scores) == [1]
    with pytest.raises(ValueError):
        select_k(X, y, [0])


def test_train_and_evaluate_with_cv_reports_cv_scores(tmp_path):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path, per_class=15)
    X, y = load_dataset(str(path))
    _, metrics = train_and_evaluate(X, y, k=99, k_candidates=[1, 3, 5])
    assert set(metrics["cv_macro_f1"]) == {"1", "3", "5"}
    assert metrics["k"] in (1, 3, 5)


def test_main_cv_k_writes_selected_k(tmp_path, capsys):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path, per_class=15)
    out = tmp_path / "metrics.json"
    main(["--data", str(path), "--cv-k", "1,3", "--metrics-json", str(out)])
    metrics = json.loads(out.read_text(encoding="utf-8"))
    assert metrics["k"] in (1, 3) and "cv_macro_f1" in metrics
    assert "seçilen k=" in capsys.readouterr().out


def test_per_class_metrics_match_confusion_matrix():
    # Etiket 1'in iki test örneğinden biri 2 olarak tahmin edilecek şekilde sabit örnekler.
    X = [[float(i)] for i in range(8)]
    y = [1, 1, 1, 1, 2, 2, 2, 2]
    _, m = train_and_evaluate(X, y, k=1, test_size=0.5, seed=0)
    labels, cm = m["labels"], m["confusion_matrix"]
    assert set(m["per_class"]) == {str(label) for label in labels}
    for i, label in enumerate(labels):
        pc = m["per_class"][str(label)]
        tp = cm[i][i]
        assert pc["support"] == sum(cm[i])
        assert pc["recall"] == pytest.approx(tp / sum(cm[i]))
        predicted = sum(row[i] for row in cm)
        assert pc["precision"] == pytest.approx(tp / predicted if predicted else 0.0)


def test_format_per_class_report():
    text = format_per_class_report({"0": {"precision": 1.0, "recall": 0.5, "f1": 2 / 3, "support": 4}})
    assert text.splitlines()[1].split() == ["0", "1.000", "0.500", "0.667", "4"]


def test_cli_prints_and_saves_per_class(tmp_path, capsys):
    data, metrics_path = tmp_path / "veri.csv", tmp_path / "m.json"
    _write_clustered_csv(data)
    main(["--data", str(data), "--k", "3", "--metrics-json", str(metrics_path)])
    assert "precision" in capsys.readouterr().out
    per_class = json.loads(metrics_path.read_text(encoding="utf-8"))["per_class"]
    assert set(per_class) == {"0", "2", "5"}
    assert all(v["f1"] == pytest.approx(1.0) for v in per_class.values())


def _segmented_data(rounds=5, frames=6, labels=(0, 2, 5), noise=0.02, seed=0):
    """Gerçek kayda benzer veri: her turda her etiket için `frames` ardışık kare (bir bölüm)."""
    rng = random.Random(seed)
    X, y = [], []
    for r in range(rounds):
        for label in labels:
            center = [((i * 7 + label * 13) % 11) / 10 - 0.5 + rng.gauss(0, 0.05) for i in range(OZELLIK_SAYISI)]
            for _ in range(frames):
                X.append([c + rng.gauss(0, noise) for c in center])
                y.append(label)
    return X, y


def test_segment_groups_numbers_consecutive_runs():
    assert segment_groups([0, 0, 5, 5, 0, 2]) == [0, 0, 1, 1, 2, 3]
    assert segment_groups([]) == []


def test_group_split_keeps_each_segment_on_one_side(monkeypatch):
    X, y = _segmented_data()
    captured = {}
    from sklearn.neighbors import KNeighborsClassifier

    original = KNeighborsClassifier.fit

    def spy_fit(self, X_train, y_train):
        captured["train"] = {tuple(row) for row in X_train}
        return original(self, X_train, y_train)

    monkeypatch.setattr(KNeighborsClassifier, "fit", spy_fit)
    _, metrics = train_and_evaluate(X, y, k=3, test_size=0.2, group_split=True)

    groups = segment_groups(y)
    for g in set(groups):
        sides = {tuple(X[i]) in captured["train"] for i in range(len(X)) if groups[i] == g}
        assert len(sides) == 1, f"bölüm {g} eğitim ve teste bölünmüş"
    assert metrics["split"] == "group"
    assert metrics["n_groups"] == 15
    assert metrics["n_train"] + metrics["n_test"] == len(y)
    assert metrics["n_test"] % 6 == 0  # yalnızca tam bölümler teste gider


def test_group_split_requires_two_segments_per_label():
    X, y = _segmented_data(rounds=1)
    with pytest.raises(ValueError, match="kayıt bölümü"):
        train_and_evaluate(X, y, group_split=True)


def test_group_split_with_cv_selects_k_on_groups():
    X, y = _segmented_data(rounds=6)
    _, metrics = train_and_evaluate(X, y, test_size=0.2, group_split=True, k_candidates=[1, 3, 5])
    assert set(metrics["cv_macro_f1"]) == {"1", "3", "5"}
    assert metrics["k"] in (1, 3, 5)


def test_random_split_is_default_and_reported(tmp_path):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path, per_class=10)
    X, y = load_dataset(str(path))
    _, metrics = train_and_evaluate(X, y, k=3)
    assert metrics["split"] == "random"
    assert "n_groups" not in metrics


def test_cli_group_split(tmp_path, capsys):
    X, y = _segmented_data()
    path = tmp_path / "veri.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_BASLIK)
        for label, row in zip(y, X):
            w.writerow([label] + row)
    out = tmp_path / "m.json"
    main(["--data", str(path), "--group-split", "--k", "3", "--metrics-json", str(out)])
    assert "gruplu ayrım, 15 kayıt bölümü" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["split"] == "group"


def test_baseline_predicts_majority_label_of_train_split():
    # 30 örnek "0", 10 örnek "5": baseline hep 0 der -> accuracy ~0.75, macro F1 düşük.
    X, y = [], []
    rng = random.Random(1)
    for label, n in ((0, 30), (5, 10)):
        center = 0.0 if label == 0 else 0.8
        for _ in range(n):
            X.append([center + rng.gauss(0, 0.02) for _ in range(OZELLIK_SAYISI)])
            y.append(label)
    _, metrics = train_and_evaluate(X, y, k=3, test_size=0.25, seed=0)
    base = metrics["baseline"]
    assert base["strategy"] == "most_frequent"
    assert base["accuracy"] == pytest.approx(0.8)  # stratified test: 8 tane 0, 2 tane 5
    assert base["macro_f1"] < 0.5
    assert metrics["macro_f1"] > base["macro_f1"]


def test_cli_prints_baseline(tmp_path, capsys):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path, per_class=10)
    main(["--data", str(path), "--k", "3"])
    assert "baseline (en sık etiket)" in capsys.readouterr().out


def test_refit_on_all_uses_every_sample_and_caps_k():
    X = [[0.0, 0.0], [0.1, 0.0], [1.0, 1.0], [0.9, 1.0]]
    y = [0, 0, 5, 5]
    model = refit_on_all(X, y, k=1)
    assert model.n_samples_fit_ == 4
    assert list(model.predict([[0.05, 0.0], [0.95, 1.0]])) == [0, 5]
    assert refit_on_all(X, y, k=10).n_neighbors == 4
    with pytest.raises(ValueError):
        refit_on_all([], [], k=1)


def test_cli_refit_full_saves_model_trained_on_all_rows(tmp_path, capsys):
    joblib = pytest.importorskip("joblib")
    data = tmp_path / "veri.csv"
    _write_clustered_csv(data, per_class=10)
    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "m.json"
    main(["--data", str(data), "--model-out", str(model_path), "--metrics-json", str(metrics_path),
          "--refit-full"])
    model = joblib.load(model_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert model.n_samples_fit_ == 30
    assert metrics["n_train"] < 30 and metrics["refit_full"] is True
    assert model.n_neighbors == metrics["k"]
    assert "yeniden eğitildi" in capsys.readouterr().out


def test_cli_refit_full_requires_model_out(tmp_path):
    data = tmp_path / "veri.csv"
    _write_clustered_csv(data, per_class=5)
    with pytest.raises(SystemExit):
        main(["--data", str(data), "--refit-full"])


class _FixedProbaModel:
    classes_ = [0, 2]

    def predict_proba(self, X):
        return [[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.4, 0.6]]


def test_proba_threshold_sweep_reports_coverage_and_accuracy():
    rows = proba_threshold_sweep(_FixedProbaModel(), [[0.0]] * 4, [0, 2, 2, 0], [0.0, 0.7, 0.95])
    assert [r["threshold"] for r in rows] == [0.0, 0.7, 0.95]
    assert rows[0] == {"threshold": 0.0, "coverage": 1.0, "n_kept": 4, "accuracy": 0.5}
    assert rows[1] == {"threshold": 0.7, "coverage": 0.5, "n_kept": 2, "accuracy": 1.0}
    assert rows[2]["n_kept"] == 0 and rows[2]["accuracy"] is None
    assert "-" in format_proba_sweep(rows).splitlines()[-1]


def test_proba_threshold_sweep_rejects_out_of_range():
    with pytest.raises(ValueError):
        proba_threshold_sweep(_FixedProbaModel(), [[0.0]] * 4, [0, 2, 2, 0], [1.5])


def test_cli_proba_sweep_prints_and_saves(tmp_path, capsys):
    data = tmp_path / "veri.csv"
    _write_clustered_csv(data)
    out = tmp_path / "m.json"
    main(["--data", str(data), "--proba-sweep", "0.6,1.0", "--metrics-json", str(out)])
    assert "Olasılık eşiği taraması" in capsys.readouterr().out
    sweep = json.loads(out.read_text(encoding="utf-8"))["proba_sweep"]
    assert [r["threshold"] for r in sweep] == [0.6, 1.0]
    assert sweep[0]["coverage"] >= sweep[1]["coverage"]


def test_cli_proba_sweep_rejects_bad_values(tmp_path):
    data = tmp_path / "veri.csv"
    _write_clustered_csv(data)
    with pytest.raises(SystemExit):
        main(["--data", str(data), "--proba-sweep", "0.5,abc"])
    with pytest.raises(SystemExit):
        main(["--data", str(data), "--proba-sweep", "1.2"])


def test_mirror_features_negates_only_x_and_validates_length():
    from train_classifier import mirror_features

    row = [float(i + 1) for i in range(OZELLIK_SAYISI)]
    mirrored = mirror_features(row)
    assert mirrored[0::2] == [-v for v in row[0::2]]
    assert mirrored[1::2] == row[1::2]
    assert mirror_features(mirrored) == row
    with pytest.raises(ValueError):
        mirror_features(row[:-1])


def test_augment_mirror_only_grows_train_split_and_keeps_groups():
    from train_classifier import augment_with_mirror

    X = [[0.1] * OZELLIK_SAYISI, [0.2] * OZELLIK_SAYISI]
    X_aug, y_aug, g_aug = augment_with_mirror(X, [3, 4], groups=[0, 1])
    assert len(X_aug) == 4 and y_aug == [3, 4, 3, 4] and g_aug == [0, 1, 0, 1]
    assert X_aug[2][0] == pytest.approx(-0.1) and X_aug[2][1] == pytest.approx(0.1)


def test_train_and_evaluate_with_mirror_keeps_test_set_real(tmp_path):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path)
    X, y = load_dataset(str(path))
    _, plain = train_and_evaluate(X, y, k=3, test_size=0.25)
    _, aug = train_and_evaluate(X, y, k=3, test_size=0.25, augment_mirror=True)
    assert plain["augment"] is None and aug["augment"] == "mirror"
    assert aug["n_train_original"] == plain["n_train"]
    assert aug["n_train"] == 2 * plain["n_train"]
    assert aug["n_test"] == plain["n_test"]
    assert aug["accuracy"] == pytest.approx(1.0)


def test_mirror_augmented_model_recognizes_the_other_hand(tmp_path):
    from train_classifier import mirror_features

    path = tmp_path / "veri.csv"
    _write_clustered_csv(path)
    X, y = load_dataset(str(path))
    plain = refit_on_all(X, y, k=1)
    aug = refit_on_all(X, y, k=1, augment_mirror=True)
    mirrored = [mirror_features(row) for row in X]
    assert list(aug.predict(mirrored)) == y
    assert aug.n_samples_fit_ == 2 * plain.n_samples_fit_


def test_cli_augment_mirror_reports_original_train_size(tmp_path, capsys):
    path = tmp_path / "veri.csv"
    out = tmp_path / "metrics.json"
    _write_clustered_csv(path)
    main(["--data", str(path), "--k", "3", "--augment-mirror", "--metrics-json", str(out)])
    metrics = json.loads(out.read_text(encoding="utf-8"))
    assert metrics["augment"] == "mirror"
    assert "ayna kopyalarıyla" in capsys.readouterr().out


def test_compare_models_reports_all_models_on_the_same_split(tmp_path):
    from train_classifier import format_model_comparison

    path = tmp_path / "veri.csv"
    _write_clustered_csv(path)
    X, y = load_dataset(str(path))
    _, m = train_and_evaluate(X, y, k=3, test_size=0.25, compare_models=True)
    comp = m["model_comparison"]
    assert set(comp) == {"knn", "logreg", "random_forest"}
    assert comp["knn"] == {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}
    assert all(r["macro_f1"] == pytest.approx(1.0) for r in comp.values())  # ayrık kümeler
    lines = format_model_comparison(comp, m["baseline"]).splitlines()
    assert lines[0].split() == ["model", "accuracy", "macro_f1"]
    assert lines[-1].split()[0] == "baseline" and len(lines) == 5


def test_compare_models_is_off_by_default(tmp_path):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path)
    X, y = load_dataset(str(path))
    _, m = train_and_evaluate(X, y, k=3, test_size=0.25)
    assert "model_comparison" not in m


def test_cli_compare_models_prints_table(tmp_path, capsys):
    data, metrics_path = tmp_path / "veri.csv", tmp_path / "m.json"
    _write_clustered_csv(data)
    main(["--data", str(data), "--k", "3", "--compare-models", "--metrics-json", str(metrics_path)])
    assert "Model karşılaştırması" in capsys.readouterr().out
    assert "logreg" in json.loads(metrics_path.read_text(encoding="utf-8"))["model_comparison"]


def test_stratified_subsample_keeps_every_label_and_ratio():
    from train_classifier import stratified_subsample

    y = [0] * 20 + [1] * 10 + [2] * 2
    idx = stratified_subsample(y, 0.5, seed=1)
    picked = [y[i] for i in idx]
    assert picked.count(0) == 10 and picked.count(1) == 5 and picked.count(2) == 1
    assert idx == sorted(idx) and len(set(idx)) == len(idx)
    assert stratified_subsample(y, 0.01) and set(y[i] for i in stratified_subsample(y, 0.01)) == {0, 1, 2}
    assert stratified_subsample(y, 1.0) == list(range(len(y)))
    with pytest.raises(ValueError):
        stratified_subsample(y, 0.0)


def test_learning_curve_uses_same_test_set_and_grows_training_size(tmp_path):
    from train_classifier import learning_curve

    path = tmp_path / "veri.csv"
    _write_clustered_csv(path, per_class=20)
    X, y = load_dataset(str(path))
    X_test, y_test = X[::4], y[::4]
    X_train = [row for i, row in enumerate(X) if i % 4]
    y_train = [lab for i, lab in enumerate(y) if i % 4]
    rows = learning_curve(X_train, y_train, X_test, y_test, k=3, fractions=[1.0, 0.25, 0.5])
    assert [r["fraction"] for r in rows] == [0.25, 0.5, 1.0]
    assert [r["n_train"] for r in rows] == sorted(r["n_train"] for r in rows)
    assert rows[-1]["n_train"] == len(X_train)
    assert rows[-1]["accuracy"] == 1.0  # well-separated clusters
    mirrored = learning_curve(X_train, y_train, X_test, y_test, k=3, fractions=[1.0], augment_mirror=True)
    assert mirrored[0]["n_train"] == 2 * len(X_train)


def test_main_learning_curve_writes_metrics(tmp_path, capsys):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path, per_class=20)
    out = tmp_path / "m.json"
    main(["--data", str(path), "--k", "3", "--learning-curve", "0.5,1.0", "--metrics-json", str(out)])
    metrics = json.loads(out.read_text(encoding="utf-8"))
    assert [r["fraction"] for r in metrics["learning_curve"]] == [0.5, 1.0]
    assert metrics["learning_curve"][-1]["n_train"] == metrics["n_train"]
    assert "Öğrenme eğrisi" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["0", "1.5", "a,b"])
def test_main_rejects_bad_learning_curve(tmp_path, value):
    path = tmp_path / "veri.csv"
    _write_clustered_csv(path, per_class=5)
    with pytest.raises(SystemExit):
        main(["--data", str(path), "--learning-curve", value])
