"""`--record` ile toplanan el noktalarından parmak sayısı sınıflandırıcısı eğitir ve değerlendirir.

Kullanım:
    python main.py --record veri/el_noktalari.csv          # önce veri topla
    python train_classifier.py --data veri/el_noktalari.csv --k 5 --test-size 0.2
    python train_classifier.py --data veri/el_noktalari.csv --model-out model.joblib

Model: özellikleri ölçeklemeden k-NN (özellikler `normalize_noktalar` ile zaten
bileğe göre ötelenmiş ve [-1, 1] aralığına ölçeklenmiş). Veri katmanlı (stratified)
olarak eğitim / test diye ayrılır; test kümesinde accuracy, macro F1 ve confusion
matrix raporlanır.

Not: Etiketler kural tabanlı sayımdan (`parmak_say`) gelir; bu yüzden ölçülen başarı
"model kuralı ne kadar iyi taklit ediyor" sorusunun cevabıdır. Gerçek doğruluk için
etiketleri elle kontrol edilmiş bir test kümesi gerekir.
"""
import argparse
import csv
import json
from collections import Counter
from typing import List, Optional, Tuple

from gesture import CSV_BASLIK, OZELLIK_SAYISI


def load_dataset(path: str) -> Tuple[List[List[float]], List[int]]:
    """CSV'yi okur ve (özellikler, etiketler) döndürür; biçim hatasında ValueError verir."""
    X: List[List[float]] = []
    y: List[int] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != CSV_BASLIK:
            raise ValueError(f"{path}: beklenen başlık 'etiket, x0, y0, ..., x20, y20' değil")
        for line_no, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != OZELLIK_SAYISI + 1:
                raise ValueError(f"{path}:{line_no}: {OZELLIK_SAYISI + 1} sütun bekleniyordu, gelen {len(row)}")
            y.append(int(row[0]))
            X.append([float(v) for v in row[1:]])
    if not X:
        raise ValueError(f"{path}: hiç örnek yok")
    return X, y


def train_and_evaluate(X: List[List[float]], y: List[int], k: int = 5, test_size: float = 0.2,
                       seed: int = 42) -> Tuple[object, dict]:
    """Katmanlı ayrım + k-NN eğitimi; (model, metrikler) döndürür."""
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier

    counts = Counter(y)
    if len(counts) < 2:
        raise ValueError("En az iki farklı etiket gerekli")
    rare = sorted(label for label, n in counts.items() if n < 2)
    if rare:
        raise ValueError(f"Katmanlı ayrım için her etiketten en az 2 örnek gerekli; az olanlar: {rare}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    model = KNeighborsClassifier(n_neighbors=min(k, len(X_train)))
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    labels = sorted(counts)
    metrics = {
        "n_train": len(X_train),
        "n_test": len(X_test),
        "k": model.n_neighbors,
        "labels": labels,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        "class_counts": {str(label): counts[label] for label in labels},
    }
    return model, metrics


def format_confusion_matrix(cm: List[List[int]], labels: List[int]) -> str:
    """Satır = gerçek etiket, sütun = tahmin."""
    lines = ["gerçek\\tahmin " + "".join(f"{label:>5}" for label in labels)]
    for label, row in zip(labels, cm):
        lines.append(f"{label:>13} " + "".join(f"{v:>5}" for v in row))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="El noktalarından parmak sayısı sınıflandırıcısı (k-NN)")
    parser.add_argument("--data", required=True, help="--record ile toplanan CSV dosyası")
    parser.add_argument("--k", type=int, default=5, help="k-NN komşu sayısı")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test kümesi oranı (0-1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-out", help="Eğitilen modeli joblib ile kaydet")
    parser.add_argument("--metrics-json", help="Metrikleri JSON olarak kaydet")
    args = parser.parse_args(argv)
    if not 0 < args.test_size < 1:
        parser.error("--test-size 0 ile 1 arasında olmalı")
    if args.k < 1:
        parser.error("--k en az 1 olmalı")

    X, y = load_dataset(args.data)
    model, metrics = train_and_evaluate(X, y, k=args.k, test_size=args.test_size, seed=args.seed)

    print(f"Örnek: {len(y)}  (eğitim {metrics['n_train']}, test {metrics['n_test']})  sınıflar: {metrics['class_counts']}")
    print(format_confusion_matrix(metrics["confusion_matrix"], metrics["labels"]))
    print(f"accuracy: {metrics['accuracy']:.4f}  macro_f1: {metrics['macro_f1']:.4f}  (k={metrics['k']})")

    if args.model_out:
        import joblib

        joblib.dump(model, args.model_out)
        print(f"Model kaydedildi: {args.model_out}")
    if args.metrics_json:
        with open(args.metrics_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Metrikler kaydedildi: {args.metrics_json}")


if __name__ == "__main__":
    main()
