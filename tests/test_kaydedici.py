import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gesture import NoktaKaydedici  # noqa: E402

EL = [SimpleNamespace(x=i / 21, y=i / 42) for i in range(21)]


def test_olmayan_klasore_kayit_yapilir(tmp_path):
    yol = tmp_path / "veri" / "el_noktalari.csv"
    kaydedici = NoktaKaydedici(str(yol))
    kaydedici.kaydet(3, EL)
    kaydedici.kapat()
    assert len(yol.read_text(encoding="utf-8").splitlines()) == 2


def test_yalniz_dosya_adi_da_kabul_edilir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    NoktaKaydedici("kayit.csv").kapat()
    assert (tmp_path / "kayit.csv").exists()


def test_kayit_dosya_kapanmadan_diske_yazilir(tmp_path):
    yol = tmp_path / "k.csv"
    kaydedici = NoktaKaydedici(str(yol))
    kaydedici.kaydet(5, EL)
    satirlar = yol.read_text(encoding="utf-8").splitlines()
    kaydedici.kapat()
    assert len(satirlar) == 2 and satirlar[1].startswith("5,")
