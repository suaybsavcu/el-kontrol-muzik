import argparse
import webbrowser  # Youtube açmak için

import cv2
import mediapipe as mp  # El algılama için

from gesture import (CalmaListesi, NoktaKaydedici, ParmakSayisiFiltresi, durumu_guncelle,
                     parmaklari_say)

VARSAYILAN_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def main() -> None:
    parser = argparse.ArgumentParser(description="El hareketiyle müzik açma")
    parser.add_argument("--camera", type=int, default=0, help="Kamera index'i (0 = bilgisayarın kamerası)")
    parser.add_argument("--url", action="append", default=None,
                        help="5 parmak açılınca açılacak link; birden fazla verilirse sırayla açılır")
    parser.add_argument("--stable-frames", type=int, default=5,
                        help="Hareketin kabul edilmesi için art arda gereken kare sayısı")
    parser.add_argument("--record", default=None, metavar="CSV",
                        help="Kararlı parmak sayısını etiket alarak normalize el noktalarını bu CSV'ye ekle")
    args = parser.parse_args()
    calma_listesi = CalmaListesi(args.url or [VARSAYILAN_URL])
    kaydedici = NoktaKaydedici(args.record) if args.record else None

    if not hasattr(mp, "solutions"):
        # mediapipe >= 0.10.30 eski "solutions" API'sini kaldırdı.
        raise SystemExit("Bu proje mediapipe'ın solutions API'sini kullanır: "
                         "Python 3.9-3.12 ile `pip install -r requirements.txt` kurun (mediapipe<0.10.30).")

    # El algılama için sistem
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

    # Müzik açık mı değil mi ?
    muzik_acik = False
    filtre = ParmakSayisiFiltresi(gerekli_kare=args.stable_frames)

    kamera = cv2.VideoCapture(args.camera)
    if not kamera.isOpened():
        raise SystemExit(f"Kamera açılamadı (index {args.camera})")

    print("Program başladı!")
    print("5 Parmak aç = Müzik başlat")
    print("Yumruk yap = durumu sıfırla (sonraki 5 parmak listedeki sıradaki linki açar)")
    print(f"Çalma listesinde {len(calma_listesi)} link var")
    print("Çıkmak için Q tuşuna bas")

    while True:
        basarili, goruntu = kamera.read()
        if not basarili:
            # Kamera kare vermezse cvtColor None ile çöker; temiz şekilde çık.
            print("Kameradan görüntü alınamadı, çıkılıyor.")
            break

        # Görüntüyü RGB'ye çevir (mediapipe için gerekli)
        goruntu_rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)
        sonuc = hands.process(goruntu_rgb)

        if sonuc.multi_hand_landmarks:
            el = sonuc.multi_hand_landmarks[0]  # İlk eli al
            mp_drawing.draw_landmarks(goruntu, el, mp_hands.HAND_CONNECTIONS)

            parmak_sayisi = parmaklari_say(el.landmark)
            cv2.putText(goruntu, f'Parmak: {parmak_sayisi}', (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

            # Titreşimi önlemek için yalnızca art arda aynı kalan sayıya göre karar ver.
            kararli_sayi = filtre.guncelle(parmak_sayisi)
            if kaydedici is not None and kararli_sayi is not None and kararli_sayi == parmak_sayisi:
                # Sadece filtreyle uyumlu (kararlı) kareleri kaydet: daha temiz etiketler.
                kaydedici.kaydet(kararli_sayi, el.landmark)
            if kararli_sayi is not None:
                muzik_acik, aksiyon = durumu_guncelle(kararli_sayi, muzik_acik)
                if aksiyon == "ac":
                    link = calma_listesi.siradaki()
                    print(f"5 PARMAK! Müzik Açılıyor... {link}")
                    webbrowser.open(link)
                elif aksiyon == "sifirla":
                    print("YUMRUK! Durum sıfırlandı (tarayıcı sekmesini elle kapat)")
        else:
            filtre.sifirla()

        cv2.imshow('EL KONTROL', goruntu)

        # Q tuşuna basılırsa çık
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    kamera.release()
    cv2.destroyAllWindows()
    hands.close()
    if kaydedici is not None:
        kaydedici.kapat()
        print(f"{kaydedici.sayac} örnek kaydedildi: {args.record}")


if __name__ == "__main__":
    main()
