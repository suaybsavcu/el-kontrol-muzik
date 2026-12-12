"""gesture.py için birim testleri (kamera / mediapipe gerekmez)."""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gesture import durumu_guncelle, parmaklari_say  # noqa: E402


def el(acik_parmaklar=(), bas_parmak_acik=False):
    """Sahte 21 noktalı el. acik_parmaklar: açık olacak uç index'leri (8, 12, 16, 20)."""
    pts = [SimpleNamespace(x=0.5, y=0.5) for _ in range(21)]
    for uc in (8, 12, 16, 20):
        pts[uc - 2] = SimpleNamespace(x=0.5, y=0.5)
        pts[uc] = SimpleNamespace(x=0.5, y=0.3 if uc in acik_parmaklar else 0.7)
    pts[3] = SimpleNamespace(x=0.5, y=0.5)
    pts[4] = SimpleNamespace(x=0.4 if bas_parmak_acik else 0.6, y=0.5)
    return pts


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
