"""El hareketi mantığı: parmak sayma ve müzik durum makinesi.

Kamera veya mediapipe gerektirmez, bu yüzden birim testleriyle doğrulanabilir.
"""
from typing import List, Optional, Sequence, Tuple

# Mediapipe el noktaları: parmak uçları ve bir alt eklemleri.
BAS_PARMAK_UC, BAS_PARMAK_EKLEM = 4, 3
PARMAK_UCLARI = (8, 12, 16, 20)  # işaret, orta, yüzük, serçe
ISARET_KOK, SERCE_KOK = 5, 17  # işaret ve serçe parmağın avuç içi eklemleri (MCP)


def el_yonu(landmarks: Sequence) -> int:
    """Elin görüntüdeki yönünü döndürür: serçe tarafı sağdaysa +1, soldaysa -1.

    Sağ/sol el ya da aynalanmış (selfie) görüntü fark etmeksizin baş parmağın
    hangi yöne açılacağını belirlemek için kullanılır. İki kök nokta aynı x'teyse
    (el tam yandan görünüyorsa) eski varsayım olan +1 döner.
    """
    fark = landmarks[SERCE_KOK].x - landmarks[ISARET_KOK].x
    return -1 if fark < 0 else 1


def parmaklari_say(landmarks: Sequence) -> int:
    """Açık parmak sayısını (0-5) döndürür.

    `landmarks`: `.x` ve `.y` alanı olan 21 noktalık liste (mediapipe `el.landmark`).
    Görüntü koordinatlarında y aşağı doğru artar, bu yüzden açık bir parmağın ucu
    iki eklem altındaki noktadan daha küçük y değerine sahiptir. Baş parmak yana
    açıldığı için x eksenine göre, serçe parmağın ters yönünde uzanıyorsa açık
    sayılır; böylece hem sağ hem sol elde doğru çalışır.
    """
    if len(landmarks) < 21:
        raise ValueError(f"21 el noktası bekleniyordu, gelen: {len(landmarks)}")
    bas_dx = landmarks[BAS_PARMAK_UC].x - landmarks[BAS_PARMAK_EKLEM].x
    acik = int(bas_dx * el_yonu(landmarks) < 0)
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


class ParmakSayisiFiltresi:
    """Parmak sayısını kareler arasında kararlı hale getirir (debounce).

    El algılama tek tek karelerde titreyebilir (ör. açık el bir karede 4 görünür).
    Filtre, aynı değer art arda `gerekli_kare` kez görülmeden yeni değeri kabul
    etmez; böylece müzik yanlışlıkla açılmaz ya da sıfırlanmaz.
    """

    def __init__(self, gerekli_kare: int = 5):
        if gerekli_kare < 1:
            raise ValueError(f"gerekli_kare en az 1 olmalı, verilen: {gerekli_kare}")
        self.gerekli_kare = gerekli_kare
        self.kararli: Optional[int] = None
        self._aday: Optional[int] = None
        self._sayac = 0

    def guncelle(self, parmak_sayisi: int) -> Optional[int]:
        """Yeni ölçümü ekler ve kararlı parmak sayısını (henüz yoksa None) döndürür."""
        if parmak_sayisi == self._aday:
            self._sayac += 1
        else:
            self._aday, self._sayac = parmak_sayisi, 1
        if self._sayac >= self.gerekli_kare:
            self.kararli = self._aday
        return self.kararli

    def sifirla(self) -> None:
        """El görüntüden çıkınca çağrılır; yarım kalan aday sayımı temizler."""
        self._aday, self._sayac = None, 0


class CalmaListesi:
    """Sırayla açılacak linkler. Her "ac" aksiyonunda bir sonraki şarkıya geçer.

    Liste sona gelince başa döner. Tek link verilirse her seferinde aynı link açılır
    (eski davranış). Böylece "5 parmak -> yumruk -> 5 parmak" ile sıradaki şarkı açılır.
    """

    def __init__(self, linkler: Sequence[str]):
        temiz: List[str] = [l.strip() for l in linkler if l and l.strip()]
        if not temiz:
            raise ValueError("Çalma listesi en az bir link içermeli")
        self.linkler = temiz
        self._sira = 0

    def siradaki(self) -> str:
        """Sıradaki linki döndürür ve imleci bir ilerletir (sonda başa sarar)."""
        link = self.linkler[self._sira]
        self._sira = (self._sira + 1) % len(self.linkler)
        return link

    def __len__(self) -> int:
        return len(self.linkler)
