# El Kontrol ile Müzik Açma Sistemi

Bu proje, **Web kamerası ve el hareketleri kullanarak müzik açma/kapatma** işlevi sağlar.  
Mediapipe kütüphanesi ile el ve parmakları algılar ve belirli hareketlere göre tarayıcıda bir YouTube linki açar.

---

## Özellikler
- 5 parmak açıldığında müzik başlatma
- Çalma listesi: `--url` birden fazla verilirse her "5 parmak → yumruk → 5 parmak" döngüsünde sıradaki link açılır, liste bitince başa döner
- Yumruk yapıldığında durumu sıfırlama (müziği tekrar açmaya hazır hale gelir; tarayıcı sekmesi elle kapatılır)
- Gerçek zamanlı el algılama ve çizim
- Sağ ve sol elde doğru parmak sayımı: baş parmağın açık olup olmadığı, elin yönüne (işaret ve serçe parmak köklerinin konumu) göre belirlenir
- Titreşim filtresi: hareket ancak art arda `--stable-frames` (varsayılan 5) kare boyunca aynı kalırsa uygulanır, tek karelik yanlış algılamalar müziği açmaz
- OpenCV ve Mediapipe ile kolay kullanım

---

## Gereksinimler

**Python 3.9 – 3.12** ile çalışır. Proje mediapipe'ın `solutions.hands` API'sini kullanır; bu API mediapipe 0.10.30 ve sonrasında kaldırıldığı için `requirements.txt` sürümü `<0.10.30` ile sınırlar (Python 3.13 için bu sürümlerin paketi yok).

```bash
pip install -r requirements.txt
```

## Çalıştırma

```bash
python main.py
```

Çıkmak için kamera penceresindeyken **Q** tuşuna basın.

Seçenekler:

```bash
python main.py --camera 1                                  # farklı kamera
python main.py --url "https://www.youtube.com/watch?v=..."  # kendi şarkın
python main.py --url "https://...sarki1" --url "https://...sarki2"  # çalma listesi (sırayla)
python main.py --stable-frames 8                           # daha kararlı (daha geç tepki)
```

## Proje Yapısı

```
├── main.py           # kamera döngüsü, mediapipe el algılama, tarayıcı
├── gesture.py        # parmak sayma, titreşim filtresi, müzik durum makinesi, çalma listesi (saf Python)
├── tests/            # gesture.py birim testleri (kamera gerekmez)
└── requirements.txt
```

## Testler

```bash
python -m pytest -q
```
