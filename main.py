import cv2
import mediapipe as mp  # El algılama için
import webbrowser  # Youtube açmak için


# El algılama için sistem 
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Müzik açık mı değil mi ?
muzik_acik = False

# Kamera Aç (0= bilgisayarın kamerası)
kamera = cv2.VideoCapture(0)

print("Program başladı!")
print("5 Parmak aç = Müzik başlat")
print("Yumruk yap = müzik kapat")
print("Çıkmak için Q tuşuna bas")

# Sonsuz döngü (kamera sürekli çalışsın)
while True:
    basarili, goruntu = kamera.read()
    
    # Görüntüyü RGB'ye çevir (mediapipe için gerekli)
    goruntu_rgb = cv2.cvtColor(goruntu, cv2.COLOR_BGR2RGB)

    # Eli bul
    sonuc = hands.process(goruntu_rgb)

    # Eğer el bulursa 
    if sonuc.multi_hand_landmarks:
        # İlk eli al
        el = sonuc.multi_hand_landmarks[0]
        
        # Eli çiz
        mp_drawing.draw_landmarks(goruntu, el, mp_hands.HAND_CONNECTIONS)

        # Parmak Sayısını say
        parmaklar = []
        
        # Baş parmak (x koordinatına göre)
        if el.landmark[4].x < el.landmark[3].x:
            parmaklar.append(1)
        else:
            parmaklar.append(0)
        
        # Diğer parmaklar (y koordinatına göre)
        for tip_id in [8, 12, 16, 20]:
            if el.landmark[tip_id].y < el.landmark[tip_id - 2].y:
                parmaklar.append(1)
            else:
                parmaklar.append(0)
        
        parmak_sayisi = parmaklar.count(1)

        cv2.putText(goruntu, f'Parmak: {parmak_sayisi}', (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
        
        # 5 parmak açık ve müzik kapalı mı ?
        if parmak_sayisi == 5 and muzik_acik == False:
            print("5 PARMAK! Müzik Açılıyor...")

            # Youtube Link Aç
            webbrowser.open("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
            muzik_acik = True

        # Yumruk (0 parmak) ve müzik açık mı ?
        if parmak_sayisi == 0 and muzik_acik == True:
            print("YUMRUK! Durum sıfırlandı (tarayıcı sekmesini elle kapat)")
            muzik_acik = False

    # Görüntüyü göster
    cv2.imshow('EL KONTROL', goruntu)

    # Q tuşuna basılırsa çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Her Şeyi Kapat
kamera.release()
cv2.destroyAllWindows()