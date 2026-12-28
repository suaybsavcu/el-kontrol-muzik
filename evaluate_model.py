"""Kaydedilmiş bir modeli (`train_classifier.py --model-out`) ayrı bir kayıtta değerlendirir.

Kullanım:
    python train_classifier.py --data veri/ben.csv --model-out model.joblib --refit-full
    python main.py --record veri/arkadas.csv                     # başka kişi / ışık / kamera
    python evaluate_model.py --model model.joblib --data veri/arkadas.csv --metrics-json dis_test.json

`train_classifier.py`'nin test skoru, modelin eğitildiği kayıtlardan ayrılan satırlarla
ölçülür; aynı kişi, aynı ışık ve aynı kamera. Modelin canlı kullanımda karşılaşacağı
asıl soru başka bir el / ortamda ne kadar iyi çalıştığıdır (dağılım kayması). Bu betik
modeli hiç görmediği bir CSV'de çalıştırır ve accuracy, macro F1, confusion matrix ve
sınıf bazında precision / recall / F1 raporlar. `--min-proba` verilirse `main.py
--min-proba` ile aynı kural uygulanır: kapsama (kabul edilen kare oranı) ve yalnızca
kabul edilen karelerdeki accuracy de yazdırılır.
"""
import argparse
import json
from typing import List, Optional, Sequence

from train_classifier import format_confusion_matrix, format_per_class_report, load_dataset


def evaluate_saved_model(model, X: List[List[float]], y: List[int],
                         min_proba: float = 0.0) -> dict:
    """Modeli (X, y) üzerinde değerlendirir; metrik sözlüğü döndürür.

    Etiket listesi hem veride hem modelin sınıflarında geçen etiketlerin birleşimidir;
    böylece modelin hiç görmediği bir parmak sayısı da confusion matrix'te görünür.
    """
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

    if not 0.0 <= min_proba <= 1.0:
        raise ValueError(f"min_proba 0 ile 1 arasında olmalı, verilen: {min_proba}")
    y_pred = [int(p) for p in model.predict(X)]
    labels = sorted(set(y) | {int(c) for c in model.classes_})
    precision, recall, f1, support = precision_recall_fscore_support(
        y, y_pred, labels=labels, zero_division=0
    )
    metrics = {
        "n": len(y),
        "labels": labels,
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_f1": float(f1_score(y, y_pred, labels=sorted(set(y)), average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=labels).tolist(),
        "per_class": {
            str(label): {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for label, p, r, f, n in zip(labels, precision, recall, f1, support)
        },
        "unseen_labels": sorted(set(y) - {int(c) for c in model.classes_}),
    }
    if min_proba > 0:
        top = [max(row) for row in model.predict_proba(X)]
        accepted = [i for i, p in enumerate(top) if p >= min_proba]
        metrics["min_proba"] = {
            "threshold": min_proba,
            "coverage": len(accepted) / len(y),
            "accuracy_accepted": (sum(y_pred[i] == y[i] for i in accepted) / len(accepted)) if accepted else None,
        }
    return metrics


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Kaydedilmiş parmak sayısı modelini ayrı bir CSV'de değerlendirir")
    parser.add_argument("--model", required=True, help="train_classifier.py --model-out ile kaydedilen joblib")
    parser.add_argument("--data", required=True, help="Modelin görmediği, --record ile toplanmış CSV")
    parser.add_argument("--min-proba", type=float, default=0.0,
                        help="main.py --min-proba ile aynı eşik; verilirse kapsama ve kabul edilen kare accuracy'si")
    parser.add_argument("--metrics-json", help="Metrikleri JSON olarak kaydet")
    args = parser.parse_args(argv)
    if not 0.0 <= args.min_proba <= 1.0:
        parser.error("--min-proba 0 ile 1 arasında olmalı")

    import joblib

    model = joblib.load(args.model)
    X, y = load_dataset(args.data)
    metrics = evaluate_saved_model(model, X, y, min_proba=args.min_proba)

    print(f"Örnek: {metrics['n']}  ({args.data})")
    if metrics["unseen_labels"]:
        print(f"Uyarı: model bu etiketleri eğitimde hiç görmedi: {metrics['unseen_labels']}")
    print(format_confusion_matrix(metrics["confusion_matrix"], metrics["labels"]))
    print(format_per_class_report(metrics["per_class"]))
    print(f"accuracy: {metrics['accuracy']:.4f}  macro_f1: {metrics['macro_f1']:.4f}")
    if "min_proba" in metrics:
        mp = metrics["min_proba"]
        acc = "n/a" if mp["accuracy_accepted"] is None else f"{mp['accuracy_accepted']:.4f}"
        print(f"--min-proba {mp['threshold']}: kapsama {mp['coverage']:.4f}, kabul edilenlerde accuracy {acc}")
    if args.metrics_json:
        with open(args.metrics_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Metrikler kaydedildi: {args.metrics_json}")


if __name__ == "__main__":
    main()
