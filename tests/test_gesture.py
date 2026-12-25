"""gesture.py için birim testleri (kamera / mediapipe gerekmez)."""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import csv  # noqa: E402

from gesture import (  # noqa: E402
    CSV_BASLIK,
    OZELLIK_SAYISI,
    CalmaListesi,
    NoktaKaydedici,
    ParmakSayisiFiltresi,
    durumu_guncelle,
    model_ile_say,
    el_yonu,
    normalize_noktalar,
    parmaklari_say,
)


def el(acik_parmaklar=(), bas_parmak_acik=False):
    """Sahte 21 noktalı el. acik_parmaklar: açık olacak uç index'leri (8, 12, 16, 20)."""
    pts = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
    for uc in (8, 12, 16, 20):
        pts[uc - 2] = SimpleNamespace(x=0.5, y=0.5)
        pts[uc] = SimpleNamespace(x=0.5, y=0.3 if uc in acik_parmaklar else 0.7)
    pts[3] = SimpleNamespace(x=0.5, y=0.5)
    pts[4] = SimpleNamespace(x=0.4 if bas_parmak_acik else 0.6, y=0.5)
    return pts


def aynali(pts):
    """Eli yatayda aynalar (sağ el <-> sol el / selfie görüntüsü)."""
    return [SimpleNamespace(x=1.0 - p.x, y=p.y) for p in pts]


def yonlu_el(acik_parmaklar=(), bas_parmak_acik=False):
    """Serçe tarafı sağda olan el (işaret kökü x=0.45, serçe kökü x=0.6)."""
    pts = el(acik_parmaklar, bas_parmak_acik)
    pts[5] = SimpleNamespace(x=0.45, y=0.6)
    pts[17] = SimpleNamespace(x=0.6, y=0.6)
    return pts


def test_hand_direction():
    assert el_yonu(yonlu_el()) == 1
    assert el_yonu(aynali(yonlu_el())) == -1


@pytest.mark.parametrize("bas_acik", [True, False])
def test_thumb_works_for_both_hands(bas_acik):
    sag = yonlu_el((8, 12, 16, 20), bas_parmak_acik=bas_acik)
    beklenen = 5 if bas_acik else 4
    assert parmaklari_say(sag) == beklenen
    assert parmaklari_say(aynali(sag)) == beklenen


def test_open_hand_counts_five():
    assert parmaklari_say(el((8, 12, 16, 20), bas_parmak_acik=True)) == 5


def test_fist_counts_zero():
    assert parmaklari_say(el()) == 0


def test_partial_hand():
    assert parmaklari_say(el((8, 12))) == 2


def test_rejects_short_landmark_list():
    with pytest.raises(ValueError):
        parmaklari_say(el()[:10])


@pytest.mark.parametrize("parmak, acik, beklenen", [
    (5, False, (True, "ac")),
    (5, True, (True, None)),       # el açık kaldıkça link tekrar açılmaz
    (0, True, (False, "sifirla")),
    (0, False, (False, None)),
    (3, True, (True, None)),
])
def test_state_machine(parmak, acik, beklenen):
    assert durumu_guncelle(parmak, acik) == beklenen


def test_filter_requires_consecutive_frames():
    f = ParmakSayisiFiltresi(gerekli_kare=3)
    assert f.guncelle(5) is None
    assert f.guncelle(5) is None
    assert f.guncelle(5) == 5


def test_filter_ignores_single_frame_flicker():
    f = ParmakSayisiFiltresi(gerekli_kare=3)
    for _ in range(3):
        f.guncelle(5)
    assert f.guncelle(4) == 5      # tek karelik titreşim kabul edilmez
    assert f.guncelle(5) == 5
    for _ in range(3):
        last = f.guncelle(0)
    assert last == 0


def test_filter_reset_clears_partial_candidate():
    f = ParmakSayisiFiltresi(gerekli_kare=2)
    f.guncelle(0)
    f.sifirla()
    assert f.guncelle(0) is None
    assert f.guncelle(0) == 0


def test_filter_rejects_invalid_frame_count():
    with pytest.raises(ValueError):
        ParmakSayisiFiltresi(gerekli_kare=0)


def test_playlist_cycles_through_links():
    liste = CalmaListesi(["a", " b ", ""])
    assert len(liste) == 2
    assert [liste.siradaki() for _ in range(5)] == ["a", "b", "a", "b", "a"]


def test_playlist_with_single_link_repeats_it():
    liste = CalmaListesi(["tek"])
    assert liste.siradaki() == liste.siradaki() == "tek"


def test_playlist_rejects_empty():
    with pytest.raises(ValueError):
        CalmaListesi(["", "  "])


def test_normalize_is_translation_and_scale_invariant():
    pts = yonlu_el(acik_parmaklar=(8, 12), bas_parmak_acik=True)
    kaydir_buyut = [SimpleNamespace(x=0.1 + 0.5 * p.x, y=0.2 + 0.5 * p.y) for p in pts]
    a, b = normalize_noktalar(pts), normalize_noktalar(kaydir_buyut)
    assert len(a) == OZELLIK_SAYISI
    assert a == pytest.approx(b, abs=1e-5)
    assert a[0] == 0.0 and a[1] == 0.0  # bilek orijinde
    assert max(abs(v) for v in a) <= 1.0 + 1e-9


def test_normalize_degenerate_hand_returns_zeros():
    pts = [SimpleNamespace(x=0.3, y=0.3) for _ in range(21)]
    assert normalize_noktalar(pts) == [0.0] * OZELLIK_SAYISI


def test_normalize_rejects_short_input():
    with pytest.raises(ValueError):
        normalize_noktalar([SimpleNamespace(x=0, y=0)] * 5)


def test_kaydedici_writes_header_once_and_appends(tmp_path):
    yol = str(tmp_path / "noktalar.csv")
    k = NoktaKaydedici(yol)
    k.kaydet(5, yonlu_el(acik_parmaklar=(8, 12, 16, 20), bas_parmak_acik=True))
    k.kapat()
    k = NoktaKaydedici(yol)
    k.kaydet(0, yonlu_el())
    k.kapat()
    with open(yol, newline="", encoding="utf-8") as f:
        satirlar = list(csv.reader(f))
    assert satirlar[0] == CSV_BASLIK
    assert [r[0] for r in satirlar[1:]] == ["5", "0"]
    assert all(len(r) == 1 + OZELLIK_SAYISI for r in satirlar[1:])


def test_kaydedici_rejects_existing_file_with_wrong_header(tmp_path):
    yol = tmp_path / "baska.csv"
    yol.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="başlık"):
        NoktaKaydedici(str(yol))
    # Dosyaya hiçbir şey eklenmemeli.
    assert yol.read_text(encoding="utf-8") == "a,b,c\n1,2,3\n"


def test_kaydedici_appends_to_empty_file_with_header(tmp_path):
    yol = tmp_path / "bos.csv"
    yol.write_text("", encoding="utf-8")
    k = NoktaKaydedici(str(yol))
    k.kaydet(0, yonlu_el())
    k.kapat()
    with open(yol, newline="", encoding="utf-8") as f:
        satirlar = list(csv.reader(f))
    assert satirlar[0] == CSV_BASLIK and len(satirlar) == 2


class _SabitModel:
    """predict / predict_proba arayüzlü sahte sınıflandırıcı."""

    classes_ = [0, 5]

    def __init__(self, olasiliklar):
        self.olasiliklar = olasiliklar
        self.gelen = None

    def predict(self, X):
        self.gelen = X
        return [self.classes_[max(range(2), key=self.olasiliklar.__getitem__)]]

    def predict_proba(self, X):
        self.gelen = X
        return [self.olasiliklar]


def test_model_ile_say_uses_normalized_features():
    model = _SabitModel([0.2, 0.8])
    pts = [SimpleNamespace(x=0.1 * (i % 5), y=0.05 * i) for i in range(21)]
    assert model_ile_say(model, pts) == 5
    assert model.gelen == [normalize_noktalar(pts)]


def test_model_ile_say_returns_none_when_unsure():
    pts = [SimpleNamespace(x=0.1 * (i % 5), y=0.05 * i) for i in range(21)]
    assert model_ile_say(_SabitModel([0.55, 0.45]), pts, min_olasilik=0.7) is None
    assert model_ile_say(_SabitModel([0.1, 0.9]), pts, min_olasilik=0.7) == 5


def test_model_ile_say_rejects_bad_threshold():
    pts = [SimpleNamespace(x=0.1 * (i % 5), y=0.05 * i) for i in range(21)]
    with pytest.raises(ValueError):
        model_ile_say(_SabitModel([0.5, 0.5]), pts, min_olasilik=1.5)


def test_model_ile_say_with_real_knn():
    knn_mod = pytest.importorskip("sklearn.neighbors")
    acik = yonlu_el(acik_parmaklar=(8, 12, 16, 20), bas_parmak_acik=True)
    yumruk = yonlu_el()
    X = [normalize_noktalar(acik), normalize_noktalar(yumruk)] * 3
    y = [5, 0] * 3
    model = knn_mod.KNeighborsClassifier(n_neighbors=3).fit(X, y)
    assert model_ile_say(model, acik) == 5
    assert model_ile_say(model, yumruk, min_olasilik=0.9) == 0
