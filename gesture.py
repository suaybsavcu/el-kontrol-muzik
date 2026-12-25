"""El hareketi mantığı: parmak sayma ve müzik durum makinesi.

Kamera veya mediapipe gerektirmez, bu yüzden birim testleriyle doğrulanabilir.
"""
import csv
import math
import os
from typing import List, Optional, Sequence, TextIO, Tuple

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


BILEK = 0  # mediapipe: bilek noktası
OZELLIK_SAYISI = 42  # 21 nokta x (x, y)
CSV_BASLIK = ["etiket"] + [f"{eksen}{i}" for i in range(21) for eksen in ("x", "y")]


def normalize_noktalar(landmarks: Sequence) -> List[float]:
    """21 el noktasını konum ve ölçekten bağımsız 42 boyutlu özelliğe çevirir.

    Noktalar bileğe göre ötelenir ve bilekten en uzak noktanın mesafesine bölünür;
    böylece el kameraya yakın/uzak ya da karenin herhangi bir yerinde olsa da aynı
    hareket benzer bir vektör üretir. İleride bir sınıflandırıcı (ör. k-NN, MLP)
    eğitmek için kullanılır.
    """
    if len(landmarks) < 21:
        raise ValueError(f"21 el noktası bekleniyordu, gelen: {len(landmarks)}")
    bx, by = landmarks[BILEK].x, landmarks[BILEK].y
    rel = [(p.x - bx, p.y - by) for p in landmarks[:21]]
    olcek = max(math.hypot(x, y) for x, y in rel)
    if olcek == 0:
        return [0.0] * OZELLIK_SAYISI
    return [round(v / olcek, 6) for xy in rel for v in xy]


def model_ile_say(model, landmarks: Sequence, min_olasilik: float = 0.0) -> Optional[int]:
    """Eğitilmiş sınıflandırıcıyla (train_classifier.py) parmak sayısını tahmin eder.

    `model`, scikit-learn arayüzlü (`predict`, isteğe bağlı `predict_proba`) bir nesnedir;
    girdi `normalize_noktalar` ile aynı 42 boyutlu özelliktir. `min_olasilik` > 0 ise ve
    model en yüksek sınıf olasılığı bu eşiğin altındaysa `None` döner (emin değil);
    çağıran bu kareyi karar vermeden atlamalıdır.
    """
    if not 0.0 <= min_olasilik <= 1.0:
        raise ValueError(f"min_olasilik 0-1 arasında olmalı, verilen: {min_olasilik}")
    ozellik = [normalize_noktalar(landmarks)]
    if min_olasilik > 0:
        if not hasattr(model, "predict_proba"):
            raise ValueError("min_olasilik için modelin predict_proba metodu olmalı")
        olasiliklar = list(model.predict_proba(ozellik)[0])
        en_iyi = max(range(len(olasiliklar)), key=olasiliklar.__getitem__)
        if olasiliklar[en_iyi] < min_olasilik:
            return None
        return int(model.classes_[en_iyi])
    return int(model.predict(ozellik)[0])


class NoktaKaydedici:
    """Etiketli el noktası örneklerini CSV'ye yazar (`etiket, x0, y0, ..., x20, y20`).

    Dosya yoksa başlık satırı eklenir, varsa sona eklenir; böylece birden fazla
    oturumda toplanan örnekler tek veri setinde birikir. Var olan dosyanın ilk
    satırı `CSV_BASLIK` değilse (başka bir CSV ya da eski biçim) `ValueError`
    verilir; aksi halde yeni satırlar uyumsuz bir dosyaya eklenir ve veri seti
    ancak `train_classifier.py` okurken bozuk çıkar.
    """

    def __init__(self, yol: str):
        # README'deki `--record veri/el_noktalari.csv` komutu klasör yokken de çalışsın.
        os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
        yeni = not os.path.exists(yol) or os.path.getsize(yol) == 0
        if not yeni:
            with open(yol, newline="", encoding="utf-8") as f:
                baslik = next(csv.reader(f), None)
            if baslik != CSV_BASLIK:
                raise ValueError(f"{yol}: başlık 'etiket, x0, y0, ..., x20, y20' değil; "
                                 "bu dosyaya el noktası eklenemez (yeni bir dosya adı verin)")
        self._dosya: TextIO = open(yol, "a", newline="", encoding="utf-8")
        self._yazici = csv.writer(self._dosya)
        if yeni:
            self._yazici.writerow(CSV_BASLIK)
        self.sayac = 0

    def kaydet(self, etiket: int, landmarks: Sequence) -> None:
        self._yazici.writerow([etiket] + normalize_noktalar(landmarks))
        # Program Ctrl+C ile ya da hatayla kapanırsa toplanan örnekler tamponda kaybolmasın.
        self._dosya.flush()
        self.sayac += 1

    def kapat(self) -> None:
        self._dosya.close()
