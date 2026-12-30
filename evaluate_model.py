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
kabul edilen karelerdeki accuracy de yazdırılır. En sık karışan (gerçek -> tahmin) parmak
sayısı çiftleri de listelenir (`--top-confusions`), hata analizine nereden başlanacağını gösterir.
`--bootstrap N` accuracy ve macro F1 için %95 bootstrap güven aralığı verir.
"""
import argparse
import json
from typing import List, Optional, Sequence

from train_classifier import format_confusion_matrix, format_per_class_report, load_dataset


def top_confusions(cm: List[List[int]], labels: List[int], n: int = 3) -> List[dict]:
    """Confusion matrix'te köşegen dışındaki en büyük ``n`` hücreyi döndürür.

    Döndürür: ``[{"true": 4, "pred": 5, "count": 7, "rate": 0.35}, ...]``; ``rate`` o gerçek
    sınıfın örneklerinin yüzde kaçının bu tahmine kaydığıdır. Sıfır olan hücreler atlanır,
    eşitlikte gerçek etiket küçük olan önce gelir.
    """
    if n < 0:
        raise ValueError(f"n negatif olamaz, verilen: {n}")
    cells = []
    for i, row in enumerate(cm):
        total = sum(row)
        for j, count in enumerate(row):
            if i != j and count > 0:
                cells.append({"true": labels[i], "pred": labels[j], "count": int(count),
                              "rate": count / total})
    cells.sort(key=lambda c: (-c["count"], c["true"], c["pred"]))
    return cells[:n]


def bootstrap_ci(y_true: Sequence[int], y_pred: Sequence[int], n_boot: int = 1000,
                 seed: int = 0, alpha: float = 0.05) -> dict:
    """Accuracy ve macro F1 için yüzdelik bootstrap güven aralığı.

    Satırlar yerine koyarak ``n_boot`` kez yeniden örneklenir; her örneklemde metrik
    hesaplanıp ``alpha/2`` ve ``1 - alpha/2`` yüzdelikleri alınır. Not: ``--record``
    ile toplanan ardışık kareler birbirine çok benzer, bu yüzden aralık gerçek
    belirsizlikten dar çıkabilir; farklı kayıtlar arası fark daha güvenilir bir göstergedir.
    Döndürür: ``{"n_boot", "accuracy": [alt, üst], "macro_f1": [alt, üst]}``.
    """
    import numpy as np
    from sklearn.metrics import f1_score

    if n_boot <= 0:
        raise ValueError(f"n_boot pozitif olmalı, verilen: {n_boot}")
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true ve y_pred aynı uzunlukta ve boş olmamalı")
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, len(yt), len(yt))
        accs.append(float(np.mean(yt[idx] == yp[idx])))
        f1s.append(float(f1_score(yt[idx], yp[idx], labels=sorted(set(yt[idx].tolist())),
                                  average="macro", zero_division=0)))
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {"n_boot": n_boot,
            "accuracy": [float(v) for v in np.percentile(accs, q)],
            "macro_f1": [float(v) for v in np.percentile(f1s, q)]}


def evaluate_saved_model(model, X: List[List[float]], y: List[int],
                         min_proba: float = 0.0, top_n: int = 3, n_boot: int = 0) -> dict:
    """Modeli (X, y) üzerinde değerlendirir; metrik sözlüğü döndürür.

    Etiket listesi hem veride hem modelin sınıflarında geçen etiketlerin birleşimidir;
    böylece modelin hiç görmediği bir parmak sayısı da confusion matrix'te görünür.
    ``n_boot > 0`` ise ``bootstrap`` anahtarında güven aralıkları da döner (bkz. ``bootstrap_ci``).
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
    metrics["top_confusions"] = top_confusions(metrics["confusion_matrix"], labels, n=top_n)
    if n_boot > 0:
        metrics["bootstrap"] = bootstrap_ci(y, y_pred, n_boot=n_boot)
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
    parser.add_argument("--top-confusions", type=int, default=3, metavar="N",
                        help="En sık karışan N (gerçek -> tahmin) çiftini yazdır (varsayılan: 3, 0 = kapalı)")
    parser.add_argument("--bootstrap", type=int, default=0, metavar="N",
                        help="Accuracy ve macro F1 için N örneklemli %%95 bootstrap güven aralığı (0 = kapalı)")
    parser.add_argument("--metrics-json", help="Metrikleri JSON olarak kaydet")
    args = parser.parse_args(argv)
    if args.bootstrap < 0:
        parser.error("--bootstrap negatif olamaz")
    if not 0.0 <= args.min_proba <= 1.0:
        parser.error("--min-proba 0 ile 1 arasında olmalı")
    if args.top_confusions < 0:
        parser.error("--top-confusions negatif olamaz")

    import joblib

    model = joblib.load(args.model)
    X, y = load_dataset(args.data)
    metrics = evaluate_saved_model(model, X, y, min_proba=args.min_proba, top_n=args.top_confusions,
                                   n_boot=args.bootstrap)

    print(f"Örnek: {metrics['n']}  ({args.data})")
    if metrics["unseen_labels"]:
        print(f"Uyarı: model bu etiketleri eğitimde hiç görmedi: {metrics['unseen_labels']}")
    print(format_confusion_matrix(metrics["confusion_matrix"], metrics["labels"]))
    print(format_per_class_report(metrics["per_class"]))
    print(f"accuracy: {metrics['accuracy']:.4f}  macro_f1: {metrics['macro_f1']:.4f}")
    if "bootstrap" in metrics:
        b = metrics["bootstrap"]
        print(f"%95 bootstrap aralığı ({b['n_boot']} örneklem): accuracy [{b['accuracy'][0]:.4f}, "
              f"{b['accuracy'][1]:.4f}]  macro_f1 [{b['macro_f1'][0]:.4f}, {b['macro_f1'][1]:.4f}]")
    if args.top_confusions > 0:
        if metrics["top_confusions"]:
            print("En sık karışan çiftler (gerçek -> tahmin):")
            for c in metrics["top_confusions"]:
                print(f"  {c['true']} -> {c['pred']}: {c['count']} örnek (%{100 * c['rate']:.1f})")
        else:
            print("Karışan çift yok.")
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
