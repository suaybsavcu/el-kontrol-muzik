"""`--record` ile toplanan el noktalarından parmak sayısı sınıflandırıcısı eğitir ve değerlendirir.

Kullanım:
    python main.py --record veri/el_noktalari.csv          # önce veri topla
    python train_classifier.py --data veri/el_noktalari.csv --k 5 --test-size 0.2
    python train_classifier.py --data veri/el_noktalari.csv --model-out model.joblib
    python train_classifier.py --data veri/el_noktalari.csv --cv-k 1,3,5,7,9   # k'yı CV ile seç
    python train_classifier.py --data veri/el_noktalari.csv --group-split      # kayıt bölümlerine göre ayır
    python train_classifier.py --data veri/el_noktalari.csv --model-out model.joblib --refit-full
    python train_classifier.py --data veri/el_noktalari.csv --proba-sweep 0.6,0.8,1.0  # --min-proba seç
    python train_classifier.py --data veri/el_noktalari.csv --augment-mirror   # sol/sağ el ayna kopyası
    python train_classifier.py --data veri/el_noktalari.csv --compare-models   # k-NN'i LogReg / RF ile kıyasla
    python train_classifier.py --data veri/el_noktalari.csv --learning-curve 0.25,0.5,1.0  # daha çok veri gerekli mi?

Model: özellikleri ölçeklemeden k-NN (özellikler `normalize_noktalar` ile zaten
bileğe göre ötelenmiş ve [-1, 1] aralığına ölçeklenmiş). Veri katmanlı (stratified)
olarak eğitim / test diye ayrılır; test kümesinde accuracy, macro F1, confusion
matrix, sınıf bazında precision / recall / F1 ve karşılaştırma için en sık etiketi
tahmin eden baseline raporlanır. `--cv-k` verilirse k, yalnızca eğitim kümesinde katmanlı
çapraz doğrulama (macro F1) ile seçilir; test kümesi seçimde hiç kullanılmaz.

`--record` art arda gelen, neredeyse aynı kareleri kaydeder. Rastgele ayrımda bir
karenin komşusu eğitimde, kendisi testte olur ve skor iyimser çıkar (sızıntı).
`--group-split` ile CSV'deki aynı etiketli ardışık satırlar tek bir "kayıt bölümü"
sayılır ve bir bölüm ya tamamen eğitimde ya tamamen testte kalır (CV katları da öyle).

`--proba-sweep` her olasılık eşiği için test kümesinde kapsamayı (en yüksek sınıf
olasılığı eşiğe ulaşan karelerin oranı) ve yalnızca bu karelerdeki accuracy'yi
raporlar; `main.py --min-proba` değeri bu tabloya bakılarak seçilir.

`--augment-mirror` eğitim kümesine her satırın yatay ayna kopyasını (x koordinatları
ters işaretli) ekler: tek elle kaydedilen veri diğer eli de temsil eder. Kopyalar
yalnızca ayrımdan SONRA ve yalnızca eğitim kümesine eklenir; test kümesi gerçek
kayıtlardan oluşur ve bir test satırının aynası eğitimde bulunmaz (sızıntı olmaz).

`--compare-models` aynı eğitim / test ayrımında lojistik regresyon ve random forest da
eğitip test skorlarını k-NN ve baseline ile tek tabloda yazdırır. Kaydedilen model yine k-NN'dir.

`--learning-curve` eğitim kümesinin verilen oranlarıyla (sınıf oranı korunarak) aynı k ile
k-NN eğitip hepsini AYNI test kümesinde ölçer. Eğri son noktalarda hâlâ yükseliyorsa daha
fazla kayıt toplamak işe yarar; düzleştiyse yeni veri yerine özellik / model değişikliği gerekir.

Not: Etiketler kural tabanlı sayımdan (`parmak_say`) gelir; bu yüzden ölçülen başarı
"model kuralı ne kadar iyi taklit ediyor" sorusunun cevabıdır. Gerçek doğruluk için
etiketleri elle kontrol edilmiş bir test kümesi gerekir.
"""
import argparse
import csv
import json
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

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


def mirror_features(row: Sequence[float]) -> List[float]:
    """`normalize_noktalar` özelliğinin yatay aynası: x bileşenleri (çift indeksler) ters işaretlenir.

    Özellikler bileğe göre ötelendiği için ayna, sağ elin sol ele dönüşmesi gibidir;
    parmak sayısı (etiket) değişmez.
    """
    if len(row) != OZELLIK_SAYISI:
        raise ValueError(f"{OZELLIK_SAYISI} özellik bekleniyordu, gelen: {len(row)}")
    return [-v if i % 2 == 0 else v for i, v in enumerate(row)]


def augment_with_mirror(X: List[List[float]], y: List[int],
                        groups: Optional[Sequence[int]] = None):
    """X'e her satırın aynasını ekler; etiketler (ve varsa kayıt bölümleri) kopyalanır.

    Ayna kopya, kaynağıyla aynı kayıt bölümünde kalır; böylece gruplu CV'de bir satır
    ile aynası farklı katlara düşüp skoru şişirmez. Döndürür: (X, y, groups).
    """
    X_aug = list(X) + [mirror_features(row) for row in X]
    y_aug = list(y) + list(y)
    groups_aug = None if groups is None else list(groups) + list(groups)
    return X_aug, y_aug, groups_aug


def segment_groups(y: Sequence[int]) -> List[int]:
    """Aynı etiketli ardışık satırlara aynı grup numarasını verir: [0,0,5,5,0] -> [0,0,1,1,2].

    `--record` satırları zaman sırasıyla eklediği için her grup, bir hareketin
    kesintisiz kaydedildiği bölümdür; bölüm içindeki kareler birbirine çok benzer.
    """
    groups: List[int] = []
    for i, label in enumerate(y):
        if i == 0:
            groups.append(0)
        else:
            groups.append(groups[-1] + (label != y[i - 1]))
    return groups


def _segments_per_label(y: Sequence[int], groups: Sequence[int]) -> Dict[int, int]:
    seen: Dict[int, set] = {}
    for label, g in zip(y, groups):
        seen.setdefault(label, set()).add(g)
    return {label: len(gs) for label, gs in seen.items()}


def select_k(X_train: List[List[float]], y_train: List[int], candidates: Sequence[int],
             folds: int = 5, seed: int = 42,
             groups: Optional[Sequence[int]] = None) -> Tuple[int, Dict[int, float]]:
    """Eğitim kümesinde katmanlı k-katlı CV ile en iyi k-NN komşu sayısını seçer.

    Skor: CV katlarının ortalama macro F1'i. Eşitlikte küçük k seçilir (daha basit model).
    Kat sayısı en küçük sınıfın örnek sayısıyla sınırlanır. `groups` verilirse
    `StratifiedGroupKFold` kullanılır (bir kayıt bölümü tek bir katta kalır) ve kat
    sayısı en az bölümlü sınıfın bölüm sayısıyla sınırlanır. Döndürür: (en iyi k, {k: skor}).
    """
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
    from sklearn.neighbors import KNeighborsClassifier

    if not candidates or any(c < 1 for c in candidates):
        raise ValueError(f"k adayları pozitif tam sayı olmalı: {list(candidates)}")
    if groups is None:
        n_splits = min(folds, min(Counter(y_train).values()))
        if n_splits < 2:
            raise ValueError("CV için eğitim kümesinde her etiketten en az 2 örnek gerekli")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    else:
        n_splits = min(folds, min(_segments_per_label(y_train, groups).values()))
        if n_splits < 2:
            raise ValueError("Gruplu CV için eğitim kümesinde her etiketten en az 2 kayıt bölümü gerekli")
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    max_k = len(X_train) - len(X_train) // n_splits  # en küçük eğitim katının boyutu
    scores: Dict[int, float] = {}
    for k in sorted(set(candidates)):
        if k > max_k:
            continue
        model = KNeighborsClassifier(n_neighbors=k)
        scores[k] = float(cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro",
                                          groups=groups).mean())
    if not scores:
        raise ValueError(f"Hiçbir k adayı eğitim katı boyutundan ({max_k}) küçük değil")
    best = max(scores, key=lambda k: (scores[k], -k))
    return best, scores


def train_and_evaluate(X: List[List[float]], y: List[int], k: int = 5, test_size: float = 0.2,
                       seed: int = 42, k_candidates: Optional[Sequence[int]] = None,
                       group_split: bool = False,
                       proba_thresholds: Optional[Sequence[float]] = None,
                       augment_mirror: bool = False,
                       compare_models: bool = False,
                       learning_curve_fractions: Optional[Sequence[float]] = None) -> Tuple[object, dict]:
    """Katmanlı ayrım + k-NN eğitimi; (model, metrikler) döndürür.

    `group_split=True` ise satırlar `segment_groups` ile kayıt bölümlerine ayrılır ve
    eğitim / test ayrımı `StratifiedGroupKFold`'un ilk katıyla yapılır (test oranı
    yaklaşık `test_size`); ardışık benzer kareler iki kümeye bölünmez.

    `k_candidates` verilirse `k` yok sayılır ve komşu sayısı eğitim kümesinde
    `select_k` ile seçilir; CV skorları metriklerde `cv_macro_f1` altında döner.

    Metriklerdeki `baseline`, aynı ayrımda eğitim kümesinin en sık etiketini her
    zaman tahmin eden modelin accuracy / macro F1 değeridir. k-NN skoru bunu
    belirgin şekilde geçmiyorsa model gerçekten bir şey öğrenmemiştir (özellikle
    dengesiz veride accuracy tek başına yanıltıcıdır).

    `proba_thresholds` verilirse test kümesinde `proba_threshold_sweep` çalıştırılır ve
    sonuç metriklerde `proba_sweep` altında döner.

    `augment_mirror=True` ise ayrımdan sonra yalnızca eğitim kümesine ayna kopyalar
    eklenir (bkz. `augment_with_mirror`); `n_train` artırılmış boyutu, `n_train_original`
    kopyasız boyutu verir. Test kümesi değişmez.

    `compare_models=True` ise aynı eğitim kümesinde lojistik regresyon ve random forest
    eğitilir; test skorları metriklerde `model_comparison` altında döner (k-NN dahil).

    `learning_curve_fractions` verilirse seçilen k ile `learning_curve` çalıştırılır ve
    sonuç metriklerde `learning_curve` altında döner (test kümesi her oranda aynıdır).
    """
    from sklearn.dummy import DummyClassifier
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split
    from sklearn.neighbors import KNeighborsClassifier

    counts = Counter(y)
    if len(counts) < 2:
        raise ValueError("En az iki farklı etiket gerekli")
    rare = sorted(label for label, n in counts.items() if n < 2)
    if rare:
        raise ValueError(f"Katmanlı ayrım için her etiketten en az 2 örnek gerekli; az olanlar: {rare}")

    groups_train = None
    if group_split:
        groups = segment_groups(y)
        few = sorted(label for label, n in _segments_per_label(y, groups).items() if n < 2)
        if few:
            raise ValueError(f"--group-split için her etiketten en az 2 kayıt bölümü gerekli; az olanlar: {few}")
        n_splits = max(2, round(1 / test_size))
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        X_train, X_test = [X[i] for i in train_idx], [X[i] for i in test_idx]
        y_train, y_test = [y[i] for i in train_idx], [y[i] for i in test_idx]
        groups_train = [groups[i] for i in train_idx]
        missing = sorted(set(counts) - set(y_train))
        if missing:
            raise ValueError(f"Gruplu ayrımda bu etiketler eğitim kümesine düşmedi: {missing}; "
                             "daha fazla kayıt bölümü toplayın ya da --seed değiştirin")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )
    n_train_original = len(X_train)
    X_train_original, y_train_original = X_train, y_train
    if augment_mirror:
        X_train, y_train, groups_train = augment_with_mirror(X_train, y_train, groups_train)
    cv_scores = None
    if k_candidates:
        k, cv_scores = select_k(X_train, y_train, k_candidates, seed=seed, groups=groups_train)
    model = KNeighborsClassifier(n_neighbors=min(k, len(X_train)))
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    baseline_pred = DummyClassifier(strategy="most_frequent").fit(X_train, y_train).predict(X_test)

    labels = sorted(counts)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, zero_division=0
    )
    metrics = {
        "n_train": len(X_train),
        "n_train_original": n_train_original,
        "n_test": len(X_test),
        "augment": "mirror" if augment_mirror else None,
        "k": model.n_neighbors,
        "split": "group" if group_split else "random",
        "labels": labels,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, labels=labels, average="macro", zero_division=0)),
        "baseline": {
            "strategy": "most_frequent",
            "accuracy": float(accuracy_score(y_test, baseline_pred)),
            "macro_f1": float(f1_score(y_test, baseline_pred, labels=labels, average="macro", zero_division=0)),
        },
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
        "class_counts": {str(label): counts[label] for label in labels},
        "per_class": {
            str(label): {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for label, p, r, f, n in zip(labels, precision, recall, f1, support)
        },
    }
    if group_split:
        metrics["n_groups"] = len(set(segment_groups(y)))
    if proba_thresholds:
        metrics["proba_sweep"] = proba_threshold_sweep(model, X_test, y_test, proba_thresholds)
    if compare_models:
        metrics["model_comparison"] = compare_classifiers(X_train, y_train, X_test, y_test, labels, seed)
        metrics["model_comparison"]["knn"] = {"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]}
    if learning_curve_fractions:
        metrics["learning_curve"] = learning_curve(X_train_original, y_train_original, X_test, y_test,
                                                   model.n_neighbors, learning_curve_fractions, seed,
                                                   augment_mirror=augment_mirror)
    if cv_scores is not None:
        metrics["cv_macro_f1"] = {str(c): v for c, v in cv_scores.items()}
    return model, metrics


def stratified_subsample(y: Sequence[int], fraction: float, seed: int = 42) -> List[int]:
    """Her etiketten ``round(fraction * n)`` (en az 1) satırın indeksini rastgele seçer.

    Sınıf oranı korunur ve hiçbir etiket eğitimden tamamen düşmez. İndeksler sıralı döner.
    """
    import random

    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction (0, 1] aralığında olmalı, verilen: {fraction}")
    rng = random.Random(seed)
    by_label: Dict[int, List[int]] = {}
    for i, label in enumerate(y):
        by_label.setdefault(label, []).append(i)
    chosen: List[int] = []
    for label in sorted(by_label):
        idx = by_label[label]
        n = max(1, round(fraction * len(idx)))
        chosen.extend(rng.sample(idx, n))
    return sorted(chosen)


def learning_curve(X_train: List[List[float]], y_train: List[int], X_test: List[List[float]],
                   y_test: List[int], k: int, fractions: Sequence[float], seed: int = 42,
                   augment_mirror: bool = False) -> List[dict]:
    """Eğitim kümesinin her oranıyla k-NN eğitir ve sabit test kümesinde skorlar.

    `X_train` ayna kopyası EKLENMEMİŞ eğitim kümesidir; `augment_mirror=True` ise kopyalar
    alt örneklemeden sonra eklenir (ana eğitimle aynı kural). Her satır:
    ``{"fraction", "n_train", "accuracy", "macro_f1"}``; `n_train` kopyalar dahil boyuttur.
    """
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.neighbors import KNeighborsClassifier

    labels = sorted(set(y_train) | set(y_test))
    rows = []
    for fraction in sorted(set(fractions)):
        idx = stratified_subsample(y_train, fraction, seed)
        X_sub, y_sub = [X_train[i] for i in idx], [y_train[i] for i in idx]
        if augment_mirror:
            X_sub, y_sub, _ = augment_with_mirror(X_sub, y_sub)
        model = KNeighborsClassifier(n_neighbors=min(k, len(X_sub))).fit(X_sub, y_sub)
        pred = model.predict(X_test)
        rows.append({
            "fraction": float(fraction),
            "n_train": len(X_sub),
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, labels=labels, average="macro", zero_division=0)),
        })
    return rows


def format_learning_curve(rows: List[dict]) -> str:
    """Öğrenme eğrisi tablosu: oran / eğitim boyutu / accuracy / macro F1."""
    lines = [f"{'oran':>6} {'eğitim':>7} {'accuracy':>9} {'macro_f1':>9}"]
    lines += [f"{r['fraction']:>6.2f} {r['n_train']:>7} {r['accuracy']:>9.4f} {r['macro_f1']:>9.4f}"
              for r in rows]
    return "\n".join(lines)


def compare_classifiers(X_train: List[List[float]], y_train: List[int], X_test: List[List[float]],
                        y_test: List[int], labels: Sequence[int], seed: int = 42) -> Dict[str, Dict[str, float]]:
    """Aynı ayrımda lojistik regresyon ve random forest'ı eğitip test skorlarını döndürür.

    k-NN'in bu veri için doğru seçim olup olmadığını görmek içindir: 42 boyutlu,
    normalize edilmiş el noktalarında basit doğrusal bir model de yeterli olabilir.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    candidates = {
        "logreg": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=seed),
    }
    results = {}
    for name, clf in candidates.items():
        pred = clf.fit(X_train, y_train).predict(X_test)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, labels=list(labels), average="macro", zero_division=0)),
        }
    return results


def format_model_comparison(comparison: Dict[str, Dict[str, float]], baseline: Dict[str, float]) -> str:
    """Model karşılaştırmasını macro F1'e göre azalan sırada tablo olarak biçimlendirir."""
    rows = sorted(comparison.items(), key=lambda kv: kv[1]["macro_f1"], reverse=True)
    rows.append(("baseline", baseline))
    lines = [f"{'model':>14} {'accuracy':>9} {'macro_f1':>9}"]
    lines += [f"{name:>14} {m['accuracy']:>9.4f} {m['macro_f1']:>9.4f}" for name, m in rows]
    return "\n".join(lines)


def proba_threshold_sweep(model, X_test: List[List[float]], y_test: List[int],
                          thresholds: Sequence[float]) -> List[dict]:
    """Her eşik için kapsama ve kabul edilen karelerdeki accuracy'yi hesaplar.

    `main.py --min-proba` ile aynı kural kullanılır: en yüksek sınıf olasılığı eşiğin
    altındaysa kare atlanır. Eşik yükseldikçe kapsama düşer, kabul edilen karelerde
    accuracy genelde artar; bu tablo ikisi arasındaki dengeyi gösterir. Hiç kare
    kabul edilmezse `accuracy` None olur. k-NN olasılıkları 1/k'nın katlarıdır.
    """
    if any(not 0.0 <= t <= 1.0 for t in thresholds):
        raise ValueError(f"Eşikler 0-1 arasında olmalı: {list(thresholds)}")
    probas = model.predict_proba(X_test)
    classes = list(model.classes_)
    best = [max(range(len(row)), key=lambda i: row[i]) for row in probas]
    rows = []
    for t in sorted(set(thresholds)):
        kept = [j for j, row in enumerate(probas) if row[best[j]] >= t]
        correct = sum(1 for j in kept if classes[best[j]] == y_test[j])
        rows.append({
            "threshold": float(t),
            "coverage": len(kept) / len(y_test) if y_test else 0.0,
            "n_kept": len(kept),
            "accuracy": correct / len(kept) if kept else None,
        })
    return rows


def format_proba_sweep(rows: List[dict]) -> str:
    """Eşik / kapsama / kabul edilen karelerdeki accuracy tablosu."""
    lines = [f"{'eşik':>6} {'kapsama':>8} {'kare':>5} {'accuracy':>9}"]
    for r in rows:
        acc = "-" if r["accuracy"] is None else f"{r['accuracy']:.3f}"
        lines.append(f"{r['threshold']:>6.2f} {r['coverage']:>8.3f} {r['n_kept']:>5} {acc:>9}")
    return "\n".join(lines)


def refit_on_all(X: List[List[float]], y: List[int], k: int, augment_mirror: bool = False) -> object:
    """Değerlendirmede seçilen k ile k-NN'i TÜM veride (eğitim + test) yeniden eğitir.

    Test skoru ayrı tutulan küme üzerinde zaten ölçüldü; canlı kullanılacak modelin
    test örneklerini de görmesi, özellikle az veride, daha fazla komşu demek. Bu
    modelin skoru ölçülmemiştir: raporlanan metrikler eğitim kümesiyle eğitilen
    modele aittir. `augment_mirror=True` ise tüm veriye ayna kopyalar eklenir.
    """
    from sklearn.neighbors import KNeighborsClassifier

    if len(X) != len(y) or not X:
        raise ValueError("X ve y aynı uzunlukta ve boş olmayan listeler olmalı")
    if k < 1:
        raise ValueError(f"k en az 1 olmalı: {k}")
    if augment_mirror:
        X, y, _ = augment_with_mirror(X, y)
    return KNeighborsClassifier(n_neighbors=min(k, len(X))).fit(X, y)


def format_confusion_matrix(cm: List[List[int]], labels: List[int]) -> str:
    """Satır = gerçek etiket, sütun = tahmin."""
    lines = ["gerçek\\tahmin " + "".join(f"{label:>5}" for label in labels)]
    for label, row in zip(labels, cm):
        lines.append(f"{label:>13} " + "".join(f"{v:>5}" for v in row))
    return "\n".join(lines)


def format_per_class_report(per_class: Dict[str, Dict[str, float]]) -> str:
    """Test kümesindeki her etiket için precision / recall / F1 / destek (örnek sayısı) tablosu."""
    lines = [f"{'etiket':>6} {'precision':>9} {'recall':>7} {'f1':>6} {'destek':>6}"]
    for label, m in per_class.items():
        lines.append(f"{label:>6} {m['precision']:>9.3f} {m['recall']:>7.3f} {m['f1']:>6.3f} {int(m['support']):>6}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="El noktalarından parmak sayısı sınıflandırıcısı (k-NN)")
    parser.add_argument("--data", required=True, help="--record ile toplanan CSV dosyası")
    parser.add_argument("--k", type=int, default=5, help="k-NN komşu sayısı")
    parser.add_argument("--cv-k", help="Virgülle ayrılmış k adayları (ör. 1,3,5,7); verilirse k "
                                       "eğitim kümesinde çapraz doğrulama ile seçilir ve --k yok sayılır")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test kümesi oranı (0-1)")
    parser.add_argument("--group-split", action="store_true",
                        help="Aynı etiketli ardışık satırları (kayıt bölümü) bölmeden ayır; "
                             "ardışık benzer karelerin test skorunu şişirmesini önler")
    parser.add_argument("--augment-mirror", action="store_true",
                        help="Eğitim kümesine her satırın yatay ayna kopyasını ekle (diğer el için); "
                             "test kümesi değişmez")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-out", help="Eğitilen modeli joblib ile kaydet")
    parser.add_argument("--metrics-json", help="Metrikleri JSON olarak kaydet")
    parser.add_argument("--refit-full", action="store_true",
                        help="--model-out ile: değerlendirmeden sonra modeli seçilen k ile tüm veride "
                             "yeniden eğitip öyle kaydet (raporlanan skor ayrı test kümesinden gelir)")
    parser.add_argument("--compare-models", action="store_true",
                        help="Aynı ayrımda lojistik regresyon ve random forest'ı da eğitip k-NN ile karşılaştır")
    parser.add_argument("--proba-sweep", help="Virgülle ayrılmış olasılık eşikleri (ör. 0.6,0.8,1.0); "
                                              "her eşik için test kümesinde kapsama ve accuracy raporlanır "
                                              "(main.py --min-proba seçimi için)")
    parser.add_argument("--learning-curve", help="Virgülle ayrılmış eğitim kümesi oranları (ör. 0.25,0.5,1.0); "
                                                 "her oranla eğitilen k-NN aynı test kümesinde ölçülür")
    args = parser.parse_args(argv)
    if not 0 < args.test_size < 1:
        parser.error("--test-size 0 ile 1 arasında olmalı")
    if args.k < 1:
        parser.error("--k en az 1 olmalı")
    if args.refit_full and not args.model_out:
        parser.error("--refit-full yalnızca --model-out ile kullanılır")

    k_candidates = None
    if args.cv_k:
        try:
            k_candidates = [int(v) for v in args.cv_k.split(",") if v.strip()]
        except ValueError:
            parser.error("--cv-k virgülle ayrılmış tam sayılar olmalı (ör. 1,3,5)")
        if not k_candidates or min(k_candidates) < 1:
            parser.error("--cv-k adayları en az 1 olmalı")

    proba_thresholds = None
    if args.proba_sweep:
        try:
            proba_thresholds = [float(v) for v in args.proba_sweep.split(",") if v.strip()]
        except ValueError:
            parser.error("--proba-sweep virgülle ayrılmış sayılar olmalı (ör. 0.6,0.8)")
        if not proba_thresholds or not all(0.0 <= t <= 1.0 for t in proba_thresholds):
            parser.error("--proba-sweep eşikleri 0 ile 1 arasında olmalı")

    lc_fractions = None
    if args.learning_curve:
        try:
            lc_fractions = [float(v) for v in args.learning_curve.split(",") if v.strip()]
        except ValueError:
            parser.error("--learning-curve virgülle ayrılmış sayılar olmalı (ör. 0.25,0.5,1.0)")
        if not lc_fractions or not all(0.0 < f <= 1.0 for f in lc_fractions):
            parser.error("--learning-curve oranları 0'dan büyük ve en fazla 1 olmalı")

    X, y = load_dataset(args.data)
    model, metrics = train_and_evaluate(X, y, k=args.k, test_size=args.test_size, seed=args.seed,
                                        k_candidates=k_candidates, group_split=args.group_split,
                                        proba_thresholds=proba_thresholds,
                                        augment_mirror=args.augment_mirror,
                                        compare_models=args.compare_models,
                                        learning_curve_fractions=lc_fractions)
    if "cv_macro_f1" in metrics:
        scores = "  ".join(f"k={c}: {v:.4f}" for c, v in metrics["cv_macro_f1"].items())
        print(f"CV macro F1 (eğitim kümesi): {scores}  -> seçilen k={metrics['k']}")

    split = (f"gruplu ayrım, {metrics['n_groups']} kayıt bölümü" if args.group_split else "rastgele ayrım")
    if args.augment_mirror:
        split += f"; eğitim ayna kopyalarıyla {metrics['n_train_original']} -> {metrics['n_train']}"
    print(f"Örnek: {len(y)}  (eğitim {metrics['n_train']}, test {metrics['n_test']}; {split})  "
          f"sınıflar: {metrics['class_counts']}")
    print(format_confusion_matrix(metrics["confusion_matrix"], metrics["labels"]))
    print(format_per_class_report(metrics["per_class"]))
    print(f"accuracy: {metrics['accuracy']:.4f}  macro_f1: {metrics['macro_f1']:.4f}  (k={metrics['k']})")
    base = metrics["baseline"]
    print(f"baseline (en sık etiket): accuracy: {base['accuracy']:.4f}  macro_f1: {base['macro_f1']:.4f}")

    if "model_comparison" in metrics:
        print("Model karşılaştırması (aynı test kümesi, macro F1'e göre sıralı):")
        print(format_model_comparison(metrics["model_comparison"], base))

    if "learning_curve" in metrics:
        print(f"Öğrenme eğrisi (aynı test kümesi, k={metrics['k']}):")
        print(format_learning_curve(metrics["learning_curve"]))

    if "proba_sweep" in metrics:
        print("Olasılık eşiği taraması (test kümesi, main.py --min-proba için):")
        print(format_proba_sweep(metrics["proba_sweep"]))

    metrics["refit_full"] = bool(args.refit_full)
    if args.model_out:
        import joblib

        if args.refit_full:
            model = refit_on_all(X, y, metrics["k"], augment_mirror=args.augment_mirror)
            n_fit = 2 * len(y) if args.augment_mirror else len(y)
            print(f"Model tüm veride ({n_fit} örnek, k={model.n_neighbors}) yeniden eğitildi")
        joblib.dump(model, args.model_out)
        print(f"Model kaydedildi: {args.model_out}")
    if args.metrics_json:
        with open(args.metrics_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"Metrikler kaydedildi: {args.metrics_json}")


if __name__ == "__main__":
    main()
