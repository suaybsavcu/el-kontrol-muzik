"""El hareketi mantığı: parmak sayma ve müzik durum makinesi.

Kamera veya mediapipe gerektirmez, bu yüzden birim testleriyle doğrulanabilir.
"""
from typing import Optional, Sequence, Tuple

# Mediapipe el noktaları: parmak uçları ve bir alt eklemleri.
BAS_PARMAK_UC, BAS_PARMAK_EKLEM = 4, 3
PARMAK_UCLARI = (8, 12, 16, 20)  # işaret, orta, yüzük, serçe


def parmaklari_say(landmarks: Sequence) -> int:
    """Açık parmak sayısını (0-5) döndürür.

    `landmarks`: `.x` ve `.y` alanı olan 21 noktalık liste (mediapipe `el.landmark`).
    Görüntü koordinatlarında y aşağı doğru artar, bu yüzden açık bir parmağın ucu
    iki eklem altındaki noktadan daha küçük y değerine sahiptir. Baş parmak yana
    açıldığı için x eksenine göre kontrol edilir.
    """
    if len(landmarks) < 21:
        raise ValueError(f"21 el noktası bekleniyordu, gelen: {len(landmarks)}")
    acik = int(landmarks[BAS_PARMAK_UC].x < landmarks[BAS_PARMAK_EKLEM].x)
    for uc in PARMAK_UCLARI:
        acik += int(landmarks[uc].y < landmarks[uc - 2].y)
    return acik


def durumu_guncelle(parmak_sayisi: int, muzik_acik: bool) -> Tuple[bool, Optional[str]]:
    """Parmak sayısına göre yeni müzik durumunu ve yapılacak aksiyonu döndürür.

    - 5 parmak ve müzik kapalı -> (True, "ac")
    - 0 parmak (yumruk) ve müzik açık -> (False, "sifirla")
    - diğer durumlar -> (muzik_acik, None)
    Böylece el açık tutulduğu sürece link her karede tekrar açılmaz.
    """
    if parmak_sayisi == 5 and not muzik_acik:
        return True, "ac"
    if parmak_sayisi == 0 and muzik_acik:
        return False, "sifirla"
    return muzik_acik, None
