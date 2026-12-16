# Sonuçlar ve el yazısı rapor çalışma rehberi

Bu dosya teslim edilecek rapor değildir. Sonuç tablolarını kullanarak açıklamaları anlayıp kendi cümlelerinle yaz.
Tüm rakamlar `src/train.py` çalıştırılarak elde edildi; uydurma sonuç yoktur.

## 1. Kapak ve amaç

Proje adı: **Elmas Özelliklerinin Makine Öğrenmesi ile Analizi**.
Kapakta kendi ad-soyadını, öğrenci numaranı, teslim tarihini, veri kümesini ve kaynağını yaz.
Bir gözlem bir elması temsil ediyor. Aynı 8 girdiyle kesim tahmini, fiyat tahmini ve doğal gruplama yapılıyor.

## 2. Veri kümesi ve kalite

Kaynak: https://ggplot2.tidyverse.org/reference/diamonds.html
CSV: https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv

Ham veri 53.940 satır ve 10 sütun. Eksik hücre yok. 146 tam tekrar kaldırıldı;
ardından carat/x/y/z alanlarından herhangi biri sıfır veya negatif olan 19 kayıt çıkarıldı.
53.775 satır kaldı. Eğitim 43.020, test 10.755 (%80 / %20).

Girdiler: carat (ağırlık), depth (toplam derinlik yüzdesi), table (üst yüzey genişliği yüzdesi),
x/y/z (mm cinsinden uzunluk/genişlik/derinlik), color (D-J), clarity (berraklık kategorisi).
`depth` yüzde, `z` mm olduğundan aynı alan değildir. `cut` beş sınıflı hedef, `price` USD fiyat hedefidir.
Her ikisi de tüm X matrislerinden çıkarıldı. Böylece 6 sayısal ve 2 kategorik olmak üzere 8 girdi var.

## 3. Deney tasarımı

Tam tekrar ve fiziksel sıfır kontrolü, test skorlarından bağımsız sabit kalite kurallarıdır.
Gruplar, 8 girdinin satır hash'i ile oluşturuldu. StratifiedGroupKFold ilk katı test olarak ayrıldı;
eğitim/test arasında aynı özellik grubundan hiçbir kayıt yok. Eğitimde ayrıca 5 katlı gruplu
stratified CV kullanıldı; regresyonda da aynı indeksler korundu.

Pipeline: sayısal medyan -> eğitim %0.5-%99.5 sınırlarına kırpma -> StandardScaler;
kategorik mod -> one-hot. Eksik değer olmasa da yeni veriye karşı doldurma adımı mevcut.
Her CV katında medyan, sınırlar, ortalama ve standart sapma yeniden yalnız o katın eğitiminden öğrenildi.
Kırpma yeni satır silmez; yalnız özellik değerini sınıra çeker, fiyat hedefini değiştirmez.

## 4. Sınıflandırma

Hedef kesim kalitesidir: Fair, Good, Very Good, Premium, Ideal. Çok sınıflı ve dengesizdir.
Baseline her zaman eğitimde en sık sınıf olan Ideal tahminini verir.
Seçim ölçütü macro-F1; katların std değeri güven aralığı değildir.

| Model | CV macro-F1 | Eğitim F1 | Test F1 |
| --- | --- | --- | --- |
| Dummy_most_frequent | 0.1142 ± 0.0000 | 0.1142 | 0.1142 |
| RandomForest | 0.7350 ± 0.0036 | 0.9246 | 0.7371 |
| ANN_32 | 0.7231 ± 0.0040 | 0.7405 | 0.7451 |
| ANN_64_32 | 0.7449 ± 0.0055 | 0.7682 | 0.7600 |

Test ölçümleri:

| Model | Accuracy | Precision macro | Recall macro | F1 macro |
| --- | --- | --- | --- | --- |
| Dummy_most_frequent | 0.3995 | 0.0799 | 0.2000 | 0.1142 |
| RandomForest | 0.7607 | 0.7670 | 0.7220 | 0.7371 |
| ANN_32 | 0.7718 | 0.7694 | 0.7261 | 0.7451 |
| ANN_64_32 | 0.7781 | 0.7730 | 0.7512 | 0.7600 |

Seçilen model ANN_64_32. ANN_32: gizli katman (32), ANN_64_32: (64,32).
İkisinde ReLU, Adam, alpha=0.001, öğrenme hızı=0.001; en fazla 160 epoch.
Erken durdurma için eğitim içinden %15 doğrulama, 15 epoch sabır. İç durdurma ölçütü accuracy;
mimari karşılaştırmasında dış CV macro-F1 kullanılır. Son eğitim 32'lik ağda 122, iki katmanlıda 78 epoch sürdü.
CV artışı 0.0218 (yaklaşık 2.18 yüzde puan). ANN test F1 0.7600, baseline 0.1142; fark 0.6458.
RF eğitim F1 0.9246 / test 0.7371; güçlü aşırı uyum işareti.
ANN eğitim 0.7682 / test 0.7600; aradaki fark daha küçük. Bu tek başına aşırı uyumun hiç olmadığı kanıtı değildir.

Karmaşıklık matrisi: satırlar gerçek, sütunlar tahmin. Aşağıdaki sırayı kâğıtta aynen koru.

| Gerçek / tahmin | Fair | Good | Ideal | Premium | Very Good |
| --- | --- | --- | --- | --- | --- |
| Fair | 269 | 35 | 1 | 12 | 3 |
| Good | 44 | 631 | 19 | 13 | 271 |
| Ideal | 1 | 5 | 3978 | 102 | 211 |
| Premium | 0 | 9 | 318 | 2025 | 395 |
| Very Good | 4 | 209 | 553 | 182 | 1465 |

Ideal sınıfında 4297 gözlemden 3978'i doğru. Very Good sınıfında 2413 gözlemden 1465'i doğru;
553'ü Ideal tahmin edildi. Birbirine yakın kesim kategorilerini ayırmak zor olabilir; bu bir yorumdur, nedensel kanıt değildir.

## 5. Regresyon

Hedef price: sürekli nicelik olarak modellenen, veri dosyasında tam dolar biçiminde kaydedilmiş fiyat.
Linear Regression ve Random Forest Regressor, eğitim ortalamasını veren DummyRegressor ile karşılaştırıldı.
RF: 120 ağaç, min_samples_leaf=2. Birincil seçim CV RMSE, düşük daha iyi.
Hücreler eğitim / test biçimindedir. MSE birimi USD²; MAE/RMSE USD, MAPE yüzdedir.

| Model | CV RMSE | MAE | MSE | RMSE | R² | MAPE % |
| --- | --- | --- | --- | --- | --- | --- |
| Dummy_mean | 3974.00 ± 36.51 | 3016.88 / 3057.10 | 15793160.89 / 16264835.90 | 3974.06 / 4032.97 | 0.0000 / -0.0004 | 187.31 / 185.83 |
| LinearRegression | 1071.88 ± 12.04 | 710.18 / 722.73 | 1147845.16 / 1196012.89 | 1071.38 / 1093.62 | 0.9273 / 0.9264 | 37.82 / 37.74 |
| RandomForestRegressor | 563.23 ± 11.30 | 134.39 / 287.34 | 79472.30 / 341372.20 | 281.91 / 584.27 | 0.9950 / 0.9790 | 3.33 / 6.78 |

Seçilen regresör Random Forest. Test RMSE baseline'a göre %85.51 azaldı.
Test MAE 287.34 USD, RMSE 584.27 USD, R² 0.9790.
Eğitim RMSE 281.91, test 584.27; aşırı uyum payı var, ancak testte baseline ve doğrusal modelin önünde.
Doğrusal model eğitim/test RMSE 1071.38 / 1093.62: fark az ama hata daha büyük;
daha basit yapısı doğrusal olmayan ilişkileri yakalamakta sınırlı kalmış olabilir.
Baseline test R²'nin -0.0004 olması mümkündür: eğitim ortalaması test ortalamasıyla tam aynı değildir.

MAE = ortalama(|y - tahmin|); MSE = ortalama((y - tahmin)²); RMSE = sqrt(MSE).
R² = 1 - hata kareleri toplamı / test ortalamasına göre toplam kareler.
MAPE = 100 × ortalama(|y - tahmin| / |y|). Fiyatlar sıfırdan uzak olduğu için hesaplandı;
ucuz elmaslarda aynı dolar hatası daha yüksek göreli hata verir.

Gerçek-tahmin grafiğinde x gerçek, y tahmin; kırmızı çizgi kusursuz tahmin çizgisidir.
Artık grafiğinde y = gerçek - tahmin: pozitif artık düşük fiyat tahmini demektir.
Grafikleri `results/figures/regression_predictions.png` dosyasından incele.

## 6. Kümeleme

K-Means yalnız eğitim girdileriyle eğitildi; fiyat ve kesim etiketi kullanılmadı.
Her k için 10 başlangıç; k=2..8. Silhouette aynı rastgele seçilmiş 3000 eğitim satırında ölçüldü.
Bu bir örneklem tahminidir, tüm veri üzerinde tam silhouette değildir. k=2 en yüksek skor.

| k | Inertia | Silhouette |
| --- | --- | --- |
| 2 | 203672.51 | 0.3190 |
| 3 | 177078.19 | 0.2353 |
| 4 | 157799.89 | 0.2363 |
| 5 | 146387.82 | 0.1775 |
| 6 | 138119.20 | 0.1512 |
| 7 | 131352.59 | 0.1457 |
| 8 | 127413.40 | 0.1317 |

Küme profilleri (eğitimde ham değerlerin ortalaması):

| Küme | Sayı | Karat | x mm | y mm | z mm | Renk modu | Berraklık modu |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 24845 | 0.465 | 4.92 | 4.92 | 3.04 | E | VS2 |
| 1 | 18175 | 1.249 | 6.84 | 6.83 | 4.22 | G | SI2 |

Küme 0: 24.845 gözlem, ortalama 0.465 karat; daha küçük boyutlar, mod E/VS2.
Küme 1: 18.175 gözlem, ortalama 1.249 karat; daha büyük boyutlar, mod G/SI2.
Mod her kaydın aynı kategoride olduğu anlamına gelmez; oranlar ayrı CSV dosyalarında.
Gruplar ağırlık ve boyutla belirgin ayrışıyor. Karat/x/y/z ilişkili olduğundan aynı boyut bilgisi birden
çok uzaklık boyutuna katkı yapıyor. Alternatif özellik ağırlıkları başka kümeler üretebilir.
Silhouette 0.3190 orta/zayıf ayrışmaya işaret eder; kümeler kusursuz ayrık değildir.
PCA yalnız 2B gösterim, kümeleme 21 sütunlu dönüştürülmüş uzayda yapıldı.

## 7. Veri sızıntısı: açıklayacağın örnekler

- Tüm veriyle StandardScaler fit etmek test dağılımını eğitime taşır. Pipeline ve önce bölme bunu önledi.
- Aynı X kaydını iki tarafa düşürmek sonucu iyimser yapabilir. Gruplu bölme bunu önledi.
- cut veya price sütununu başka görevin X'ine eklemek ödev şartını ihlal eder; ikisi de dışarıda.
- Test skoruna bakarak mimari/k seçmek test üzerinde ayar yapmak olur. Mimari CV, k eğitim silhouette ile seçildi.
- Rastgele gruplu ayrım gelecekteki tarihlerde veya farklı satıcılardaki başarımı kanıtlamaz.

## 8. Sözlü savunma çalışma kartları

**Neden üç farklı problem?**

Kesim kalitesi kategorik olduğundan sınıflandırma; fiyat sayısal olduğundan regresyon; etiket kullanmadan benzerlik aramak kümelemedir.

**Neden cut ve price X içinde yok?**

Ödev görev hedeflerinin diğer görevlerde özellik olmasını yasaklıyor. İki sütun da üç görevin girdilerinden çıkarıldı.

**Neden önce böldün?**

Test verisinin dağılımından eğitim sırasında bilgi edinmemek için. Ölçek, medyan ve kırpma sınırları yalnız eğitimden öğrenildi.

**CV sırasında Pipeline ne sağladı?**

Her katın ön işlemesi o katın eğitim kısmında yeniden fit edildi. Doğrulama kısmı yalnız transform edildi.

**Neden gruplu bölme?**

Aynı sekiz özellik değerine sahip satırların iki tarafa da düşmesi aşırı iyimser sonuç verebilir. Hash grupları birlikte tutuldu.

**Neden accuracy yeterli değil?**

Ideal sınıfı yaklaşık %40 iken Fair yaklaşık %3. En sık sınıf baseline yaklaşık %40 accuracy alıyor ama macro-F1 yalnız 0.1142.

**Macro-F1 nasıl hesaplanır?**

Her sınıf için F1 ayrı hesaplanır ve beş sınıfın aritmetik ortalaması alınır. Macro precision ve macro recall üzerinden tek F1 hesaplamak aynı şey değildir.

**ANN denemesi neyi değiştirdi?**

32 nöron yerine 64 ve 32 nöronlu iki gizli katman kullanıldı. Diğer temel ayarlar sabitken CV macro-F1 0.7231 değerinden 0.7449 değerine yükseldi.

**Neden test ile model seçmedin?**

Testi seçimde kullanmak onu doğrulama verisine dönüştürür. Sınıflandırıcı CV macro-F1, regresör CV RMSE ile seçildi.

**Aşırı uyum nerede görülüyor?**

RF sınıflandırmada eğitim F1 0.9246, test 0.7371. Regresyon RF eğitim RMSE 281.91, test 584.27. İkisi de fark gösteriyor; regresör yine baseline ve doğrusal modelden daha iyi.

**R²=0.979 ne demek?**

Bu test kümesindeki fiyat değişkenliğinin yaklaşık %97.9 kısmını model açıklıyor. Tahminlerin %97.9 oranında tam doğru olduğu anlamına gelmez.

**RMSE ile MAE neden farklı?**

RMSE büyük hataları karesinden dolayı daha fazla cezalandırır. RF test MAE 287.34 USD, RMSE 584.27 USD; bazı büyük hatalar vardır.

**K-Means neden ölçek ister?**

Öklid uzaklığında büyük ölçekli sayısal alanların baskınlığını azaltmak için. One-hot alanlar 0/1 kaldı; sayısal sütunlar standartlaştırıldı.

**Neden iki küme?**

Denediğimiz k=2..8 arasında sabit 3000 eğitim gözlemi üzerinde en yüksek silhouette 0.3190 ile k=2 oldu. Bu evrensel doğru küme sayısı değildir.

**Kümeler ne anlatıyor?**

İlk kümede ortalama 0.465 karat, diğerinde 1.249 karat var. Kümeler ağırlıklı olarak boyutla ayrışıyor; bunlar kesim sınıfları değildir.

**Yeniden üretim nasıl sağlandı?**

Seed 42, veri SHA-256 özeti, sürümler, kaynak satırları, CV skorları ve test tahminleri kaydedildi. Donanım/sürüm farkı küçük sayısal farklar yaratabilir.

## 9. Yaklaşık 10 sayfalık kendi raporunu kurma planı

1. Kapak, öğrenci bilgileri, veri kaynağı, amaç.
2. Veri tanıma: sütunlar, sayılar, kalite; neden 8 girdi kaldığı.
3. Bölme, ön işleme, gruplar ve CV mantığı.
4. Sınıflandırıcılar, ANN mimari denemesi ve model seçimi.
5. Sınıflandırma tabloları, karmaşıklık matrisi, aşırı uyum yorumu.
6. Regresyon modelleri ve metriklerin anlamı.
7. Regresyon sonuç tablosu, gerçek-tahmin ve artık grafiği, yorum.
8. Kümeleme k seçimi ve iki kümenin profilleri.
9. Sızıntı örnekleri, yeniden üretim, sınırlılıklar.
10. Üç görevin farkını kendi cümlelerinle toparla; GitHub bağlantısını en sona yaz.

Sayfa sayısı öneridir; öğretim elemanının belirlediği sabit sayı değildir.
Son teslim ödevde 20 Aralık 23:59; senin hedefin yarın hazır olması.
El yazısını CamScanner ile tek PDF'e tara; asılları ayrıca teslim et. Tüm sayfaları aynı sırayla numarala.
Dosya: OgrenciNo_Ad_Soyad_ML_F26.pdf. 3-5 dakika sözlü savunma için kartları çalış.

## 10. Çalıştırma ve bağlantılar

`python -m pip install -r requirements.txt` ardından `python src/train.py`.
Google Colab: https://colab.research.google.com/github/EminLatifBozkurt/elmas-ml/blob/main/proje.ipynb
Kaynak sözlüğü: https://ggplot2.tidyverse.org/reference/diamonds.html

GitHub: https://github.com/EminLatifBozkurt/elmas-ml
