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
- Veri toplama: `--record` ile normalize edilmiş el noktaları etiketli CSV olarak kaydedilir
- Titreşim filtresi: hareket ancak art arda `--stable-frames` (varsayılan 5) kare boyunca aynı kalırsa uygulanır, tek karelik yanlış algılamalar müziği açmaz
- Öğrenilmiş sayım: `--model` ile kural yerine `train_classifier.py`'nin eğittiği k-NN sınıflandırıcısı kullanılır; `--min-proba` ile model emin olmadığı kareler atlanır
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
python main.py --record veri/el_noktalari.csv              # el noktalarını etiketli olarak kaydet
```

### Veri toplama (`--record`)

`--record` verilirse, parmak sayısı kararlı olduğu her karede o elin 21 noktası CSV'ye eklenir: `etiket, x0, y0, ..., x20, y20` (etiket = kararlı parmak sayısı, 0–5). Noktalar bileğe göre ötelenip en uzak noktaya bölünerek normalize edilir (`normalize_noktalar`), yani elin karedeki konumu ve kameraya uzaklığı özellikleri değiştirmez. Dosya varsa sona eklenir; var olan dosyanın başlığı bu biçimde değilse (başka bir CSV) program kayda başlamadan hata verir, böylece veri seti bozulmaz. Bu veri, kural tabanlı sayıma alternatif bir makine öğrenmesi sınıflandırıcısı eğitmek için kullanılabilir.

### Veri seti kontrolü (`dataset_stats.py`)

Eğitimden önce toplanan CSV'nin dengeli olup olmadığına bakın:

```bash
python dataset_stats.py --data veri/el_noktalari.csv
python dataset_stats.py --data veri/el_noktalari.csv --max-imbalance 2 --json-out veri_ozeti.json
```

Her parmak sayısı için satır sayısı, oranı ve kaç ayrı kayıt bölümünde (aynı etiketli ardışık satırlar) toplandığı, en büyük / en küçük sınıf oranı ve birebir yinelenen satır sayısı yazdırılır. Hiç kaydı olmayan parmak sayıları, tek bölümde kaydedilmiş etiketler (`--group-split` için en az 2 bölüm gerekir), `--max-imbalance` (varsayılan 3) eşiğini aşan dengesizlik ve aynı özelliklerle farklı etiket almış satırlar için uyarı verilir. Betik model eğitmez; hangi hareketten daha fazla kayıt toplanacağını göstermek içindir.

### Sınıflandırıcı eğitimi (`train_classifier.py`)

```bash
python train_classifier.py --data veri/el_noktalari.csv --k 5 --test-size 0.2
python train_classifier.py --data veri/el_noktalari.csv --model-out model.joblib --metrics-json metrics.json
python train_classifier.py --data veri/el_noktalari.csv --cv-k 1,3,5,7,9   # k'yı çapraz doğrulamayla seç
python train_classifier.py --data veri/el_noktalari.csv --group-split    # kayıt bölümlerini bölmeden ayır
python train_classifier.py --data veri/el_noktalari.csv --model-out model.joblib --refit-full  # kaydetmeden önce tüm veride yeniden eğit
python train_classifier.py --data veri/el_noktalari.csv --proba-sweep 0.6,0.8,1.0  # --min-proba eşiğini seç
python train_classifier.py --data veri/el_noktalari.csv --augment-mirror  # eğitim kümesine sol/sağ el ayna kopyası ekle
python train_classifier.py --data veri/el_noktalari.csv --compare-models  # k-NN'i lojistik regresyon ve random forest ile kıyasla
python train_classifier.py --data veri/el_noktalari.csv --learning-curve 0.25,0.5,0.75,1.0  # daha fazla veri işe yarar mı?
```

### Ayrı bir kayıtta değerlendirme (`evaluate_model.py`)

`train_classifier.py`'nin test skoru aynı kişi, ışık ve kameradan ayrılan satırlarla ölçülür. Modelin başka bir elde / ortamda ne kadar iyi çalıştığını görmek için o ortamda ayrı bir CSV kaydedip kaydedilmiş modeli onunla değerlendirin:

```bash
python main.py --record veri/arkadas.csv          # başka kişi, ışık ya da kamera
python evaluate_model.py --model model.joblib --data veri/arkadas.csv --metrics-json dis_test.json
python evaluate_model.py --model model.joblib --data veri/arkadas.csv --min-proba 0.8  # main.py ile aynı eşik
python evaluate_model.py --model model.joblib --data veri/arkadas.csv --top-confusions 5  # en sık karışan 5 çift
python evaluate_model.py --model model.joblib --data veri/arkadas.csv --bootstrap 1000  # accuracy / macro F1 için %95 güven aralığı
```

Accuracy, macro F1, confusion matrix ve sınıf bazında precision / recall / F1 yazdırılır. Model eğitimde hiç görmediği bir parmak sayısıyla karşılaşırsa uyarı verir (JSON'da `unseen_labels`). `--min-proba` verilirse kapsama (eşiği geçen kare oranı) ve yalnızca kabul edilen karelerdeki accuracy de raporlanır (JSON'da `min_proba`). En sık karışan (gerçek -> tahmin) parmak sayısı çiftleri, o gerçek sınıfın yüzde kaçının kaydığıyla birlikte listelenir (`--top-confusions N`, varsayılan 3, `0` kapatır; JSON'da `top_confusions`); ör. `4 -> 5` öne çıkıyorsa bu iki hareket için daha çok ve daha çeşitli örnek kaydetmekle başlanabilir. `--bootstrap N` satırları N kez yeniden örnekleyerek accuracy ve macro F1 için %95 güven aralığı verir (JSON'da `bootstrap`); ardışık kareler birbirine çok benzediği için bu aralık gerçek belirsizlikten dar çıkabilir. Bu skor ile `train_classifier.py` test skoru arasındaki fark, modelin yeni ortama ne kadar genellendiğini gösterir.

Eğitilen modeli canlı kullanmak için:

```bash
python main.py --model model.joblib                  # parmak sayısını sınıflandırıcı tahmin eder
python main.py --model model.joblib --min-proba 0.8  # en yüksek sınıf olasılığı < 0.8 ise kareyi atla
```

`--model` ile ekranda sayının yanında `(model)` yazar; model emin değilse `Parmak: ?` gösterilir ve titreşim filtresi sıfırlanır. `--record` ile `--model` birlikte kullanılamaz: etiketler modelin kendi tahminlerinden değil kural tabanlı sayımdan gelmelidir.

Toplanan CSV katmanlı (stratified) olarak eğitim / test kümesine ayrılır, k-NN eğitilir ve test kümesinde accuracy, macro F1, confusion matrix ve sınıf bazında precision / recall / F1 / destek tablosu yazdırılır (`--metrics-json` çıktısında `per_class` altında). Hangi parmak sayısının en çok karıştığını macro F1'den çok bu tablo gösterir. Karşılaştırma için aynı ayrımda her zaman eğitim kümesinin en sık etiketini tahmin eden bir baseline'ın accuracy / macro F1 değeri de yazdırılır (`--metrics-json` çıktısında `baseline`); k-NN bunu belirgin şekilde geçmiyorsa model bir şey öğrenmemiştir, özellikle bir parmak sayısı veride baskınsa accuracy tek başına yanıltır. Etiketler kural tabanlı sayımdan geldiği için bu skor modelin kuralı ne kadar iyi taklit ettiğini gösterir; gerçek doğruluk için elle kontrol edilmiş bir test kümesi gerekir.

`--cv-k` verilirse komşu sayısı yalnızca eğitim kümesinde katmanlı k-katlı çapraz doğrulamayla (ortalama macro F1) seçilir; test kümesi seçime karışmadığı için raporlanan test skoru iyimser olmaz. Adayların CV skorları `--metrics-json` çıktısında `cv_macro_f1` altında yer alır.

`--record` art arda gelen, birbirine çok benzeyen kareleri kaydeder; rastgele ayrımda bir karenin neredeyse aynısı eğitimde kaldığı için test skoru iyimser çıkar. `--group-split` verilirse CSV'deki aynı etiketli ardışık satırlar tek bir kayıt bölümü sayılır ve her bölüm ya tamamen eğitimde ya tamamen testte kalır (`StratifiedGroupKFold`; `--cv-k` katları da bölümlere göre oluşur). Bunun için her parmak sayısını en az iki ayrı seferde kaydedin. `--metrics-json` çıktısında `split` (`random` / `group`) ve gruplu ayrımda `n_groups` yer alır. İki ayrımın skorları arasındaki fark, rastgele ayrımın ne kadar iyimser olduğunu gösterir.

`--refit-full` (yalnızca `--model-out` ile) değerlendirmeden sonra modeli seçilen k ile tüm veride (eğitim + test) yeniden eğitip öyle kaydeder; canlı kullanılan model ayrılan test örneklerini de görür. Yazdırılan skorlar yine eğitim kümesiyle eğitilen modelin ayrı test kümesindeki skorudur; yeniden eğitilen modelin skoru ayrıca ölçülmez. `--metrics-json` çıktısında `refit_full` alanı bunu belirtir.

`--augment-mirror` eğitim kümesine her satırın yatay ayna kopyasını (x koordinatları ters işaretli) ekler; tek elle toplanan veri diğer eli de temsil eder ve parmak sayısı etiketi değişmez. Kopyalar ayrımdan sonra yalnızca eğitim kümesine eklenir (gruplu ayrımda kaynağıyla aynı kayıt bölümünde kalır), test kümesi gerçek kayıtlardan oluşur. `--refit-full` ile birlikte kullanılırsa tüm veri aynalanarak eğitilir. `--metrics-json` çıktısında `augment` ve kopyasız eğitim boyutu `n_train_original` yer alır.

`--proba-sweep` her olasılık eşiği için test kümesinde kapsamayı (en yüksek sınıf olasılığı eşiğe ulaşan karelerin oranı) ve yalnızca kabul edilen karelerdeki accuracy'yi yazdırır; `main.py --min-proba` ile aynı kural kullanılır. Eşik yükseldikçe daha az kare kabul edilir, kabul edilenlerde hata genelde azalır. k-NN olasılıkları 1/k'nın katlarıdır (k=5 için 0.2, 0.4, ...). Sonuç `--metrics-json` çıktısında `proba_sweep` altında yer alır.

`--compare-models` aynı eğitim / test ayrımında (gruplu ayrım ve `--augment-mirror` dahil) lojistik regresyon ve random forest (200 ağaç) da eğitir; k-NN, bu iki model ve baseline'ın test accuracy / macro F1 değerlerini macro F1'e göre sıralı tek tabloda yazdırır (`--metrics-json` çıktısında `model_comparison`). k-NN'in bu veri için doğru seçim olup olmadığını gösterir; `--model-out` ile kaydedilen ve `main.py --model` ile kullanılan model yine k-NN'dir.

`--learning-curve 0.25,0.5,1.0` eğitim kümesinin bu oranlarını sınıf oranı korunarak (her etiketten en az 1 satır) seçer, aynı k ile k-NN eğitir ve hepsini aynı test kümesinde ölçer; oran / eğitim boyutu / accuracy / macro F1 tablosu yazdırılır (`--metrics-json` çıktısında `learning_curve`). `--augment-mirror` verilirse ayna kopyaları alt örneklemeden sonra eklenir. Eğri son noktalarda hâlâ yükseliyorsa daha fazla kayıt toplamak işe yarar; düzleştiyse yeni veri yerine özellik ya da model değişikliği denenmelidir.

## Proje Yapısı

```
├── main.py           # kamera döngüsü, mediapipe el algılama, tarayıcı
├── gesture.py        # parmak sayma (kural ya da eğitilmiş model: model_ile_say), titreşim filtresi, müzik durum makinesi, çalma listesi, nokta normalizasyonu ve CSV kaydı (saf Python)
├── train_classifier.py  # --record CSV'sinden k-NN eğitimi ve değerlendirmesi (accuracy, macro F1, confusion matrix, sınıf bazında P/R/F1, baseline)
├── evaluate_model.py # kaydedilmiş modeli ayrı bir CSV'de (başka kişi / ortam) değerlendirir
├── dataset_stats.py  # --record CSV'sinin sınıf dengesi, kayıt bölümleri ve yinelenen satırları
├── tests/            # gesture.py, train_classifier.py, evaluate_model.py ve dataset_stats.py birim testleri (kamera gerekmez)
└── requirements.txt
```

## Testler

```bash
python -m pytest -q
```
