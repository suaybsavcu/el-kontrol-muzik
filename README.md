# El Kontrol ile Müzik Açma Sistemi

Bu proje, **Web kamerası ve el hareketleri kullanarak müzik açma/kapatma** işlevi sağlar.  
Mediapipe kütüphanesi ile el ve parmakları algılar ve belirli hareketlere göre tarayıcıda bir YouTube linki açar.

---

## Özellikler
- 5 parmak açıldığında müzik başlatma
- Yumruk yapıldığında durumu sıfırlama (müziği tekrar açmaya hazır hale gelir; tarayıcı sekmesi elle kapatılır)
- Gerçek zamanlı el algılama ve çizim
- OpenCV ve Mediapipe ile kolay kullanım

---

## Gereksinimler

Python 3.x ile çalışır ve şu kütüphaneleri gerektirir:

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
python main.py
```

Çıkmak için kamera penceresindeyken **Q** tuşuna basın.
