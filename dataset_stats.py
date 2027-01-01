"""`--record` ile toplanan CSV'yi eğitimden önce inceler: sınıf dengesi, kayıt bölümleri, yinelenen satırlar.

Kullanım:
    python dataset_stats.py --data veri/el_noktalari.csv
    python dataset_stats.py --data veri/el_noktalari.csv --json-out veri_ozeti.json

Her parmak sayısı (0-5) için satır sayısı, oranı ve kaç ayrı kayıt bölümünde
(aynı etiketli ardışık satırlar, bkz. `train_classifier.segment_groups`) toplandığı
yazdırılır. Ayrıca en büyük / en küçük sınıf oranı (dengesizlik), birebir aynı
özellik vektörüne sahip satır sayısı ve uyarılar raporlanır:

- hiç kaydedilmemiş parmak sayısı (model o hareketi asla tahmin edemez),
- tek bölümde kaydedilmiş etiket (`--group-split` için en az 2 bölüm gerekir),
- dengesizlik oranı eşiği aşıyorsa (`--max-imbalance`, varsayılan 3) accuracy yanıltabilir,
- aynı özellikli ama farklı etiketli satırlar (kural tabanlı etiketleme çelişkisi).

Betik hiçbir şey eğitmez; ne kadar ve hangi hareketten daha fazla kayıt toplamak
gerektiğine karar vermek içindir.
"""
import argparse
import json
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence

from train_classifier import load_dataset, segment_groups

ALL_LABELS = list(range(6))  # 0-5 parmak


def dataset_summary(X: Sequence[Sequence[float]], y: Sequence[int],
                    max_imbalance: float = 3.0) -> dict:
    """Veri seti özetini ve uyarı listesini sözlük olarak döndürür.

    Döndürür: ``{"n", "per_label": {etiket: {"count", "share", "segments"}},
    "missing_labels", "imbalance_ratio", "duplicate_rows", "conflicting_rows", "warnings"}``.
    ``duplicate_rows`` ilk görülenden sonraki birebir aynı (özellik + etiket) satır sayısıdır;
    ``conflicting_rows`` aynı özelliklere sahip olup birden fazla etiket alan farklı vektör sayısıdır.
    """
    if len(X) != len(y) or not y:
        raise ValueError("X ve y aynı uzunlukta ve boş olmamalı")
    if max_imbalance < 1:
        raise ValueError(f"max_imbalance en az 1 olmalı, verilen: {max_imbalance}")

    n = len(y)
    counts = Counter(y)
    groups = segment_groups(y)
    segs: Dict[int, set] = defaultdict(set)
    for label, g in zip(y, groups):
        segs[label].add(g)
    per_label = {
        label: {"count": counts[label], "share": counts[label] / n, "segments": len(segs[label])}
        for label in sorted(counts)
    }

    labels_by_vector: Dict[tuple, set] = defaultdict(set)
    seen_rows = set()
    duplicates = 0
    for row, label in zip(X, y):
        key = tuple(row)
        if (key, label) in seen_rows:
            duplicates += 1
        seen_rows.add((key, label))
        labels_by_vector[key].add(label)
    conflicting = sum(1 for ls in labels_by_vector.values() if len(ls) > 1)

    imbalance = max(counts.values()) / min(counts.values())
    missing = [label for label in ALL_LABELS if label not in counts]

    warnings: List[str] = []
    if missing:
        warnings.append(f"Hiç kaydı olmayan parmak sayıları: {missing}")
    single = [label for label, s in per_label.items() if s["segments"] < 2]
    if single:
        warnings.append(f"Tek bölümde kaydedilmiş etiketler (--group-split için en az 2 gerekir): {single}")
    if imbalance > max_imbalance:
        warnings.append(f"Sınıf dengesizliği {imbalance:.1f}x (> {max_imbalance:g}x); "
                        "accuracy yerine macro F1'e bakın ya da az olan sınıfları daha çok kaydedin")
    if conflicting:
        warnings.append(f"{conflicting} özellik vektörü birden fazla etiketle kaydedilmiş (etiket çelişkisi)")

    return {
        "n": n,
        "per_label": per_label,
        "missing_labels": missing,
        "imbalance_ratio": imbalance,
        "duplicate_rows": duplicates,
        "conflicting_rows": conflicting,
        "warnings": warnings,
    }


def format_summary(summary: dict) -> str:
    """Özeti okunur bir tablo ve uyarı listesi olarak biçimlendirir."""
    lines = [f"Toplam satır: {summary['n']}", "etiket   satır    oran  bölüm"]
    for label, s in summary["per_label"].items():
        lines.append(f"{label:>6} {s['count']:>7} {100 * s['share']:>6.1f}% {s['segments']:>6}")
    lines.append(f"Dengesizlik (en büyük / en küçük sınıf): {summary['imbalance_ratio']:.2f}x")
    lines.append(f"Yinelenen satır: {summary['duplicate_rows']}")
    if summary["warnings"]:
        lines.append("Uyarılar:")
        lines.extend(f"  - {w}" for w in summary["warnings"])
    else:
        lines.append("Uyarı yok.")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="--record CSV'sinin sınıf dengesini ve kayıt bölümlerini özetler")
    parser.add_argument("--data", required=True, help="--record ile toplanan CSV dosyası")
    parser.add_argument("--max-imbalance", type=float, default=3.0,
                        help="Bu oranı aşan en büyük / en küçük sınıf oranında uyar (varsayılan: 3)")
    parser.add_argument("--json-out", help="Özeti JSON olarak kaydet")
    args = parser.parse_args(argv)
    if args.max_imbalance < 1:
        parser.error("--max-imbalance en az 1 olmalı")

    X, y = load_dataset(args.data)
    summary = dataset_summary(X, y, max_imbalance=args.max_imbalance)
    print(format_summary(summary))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({**summary, "per_label": {str(k): v for k, v in summary["per_label"].items()}},
                      f, indent=2, ensure_ascii=False)
        print(f"Özet kaydedildi: {args.json_out}")


if __name__ == "__main__":
    main()
