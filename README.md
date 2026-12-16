# Elmas özelliklerinden kesim, fiyat ve doğal gruplar

Depo: https://github.com/EminLatifBozkurt/elmas-ml

[Google Colab'da aç](https://colab.research.google.com/github/EminLatifBozkurt/elmas-ml/blob/main/proje.ipynb)

BMM4111 için tek veri kümesi üzerinde sınıflandırma, regresyon ve kümeleme deneyi.
Bu depo kodu ve gerçek deney çıktılarını içerir. Rapor, öğrencinin sonuçları anlayıp
kendi cümleleriyle el yazısıyla hazırlaması için ayrıca çalışma notları sunar.

## Veri ve hedefler

- Veri: [ggplot2 Diamonds açıklaması](https://ggplot2.tidyverse.org/reference/diamonds.html).
- CSV: [Seaborn veri deposu](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv).
- Ham veri: 53.940 satır, 10 sütun; SHA-256 `results/data_quality.json` ile denetlenebilir.
- Sınıflandırma hedefi: `cut`, beş kesim kalitesi kategorisi.
- Regresyon hedefi: `price`, tarihsel veri kümesindeki ABD doları cinsinden fiyat.
- Her üç görevde ortak X: `carat`, `depth`, `table`, `x`, `y`, `z`, `color`, `clarity`.
- `cut` ve `price` hiçbir görevde özellik değildir. Hedeflerden türetilmiş özellik yoktur.
- Bu çalışma güncel bir piyasa fiyatlama hizmeti değildir; tarihsel veri üzerinde model karşılaştırmasıdır.

## Çalıştırma

Python 3.12 önerilir. Proje kökünde:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python src/train.py
```

`data/diamonds.csv` depoya dahildir. İnternetsiz eğitim mümkündür.
Çıktılar `results/` ve `results/figures/` altında yeniden üretilir. CPU hızına
göre eğitim birkaç dakika veya daha uzun sürebilir. Bellek için paralellik 2 ile sınırlandırılmıştır.
Tam kullanılan sürümler `results/environment.txt` içindedir.

Google Colab için `proje.ipynb` dosyasını açın ve hücreleri sırayla çalıştırın.
Defter proje kodunu içerir; yerel bilgisayarın mutlak yollarına bağımlı değildir.
Grafik ve sonuç hücrelerinde teslim paketindeki gerçekleşmiş çıktılar da bulunur.

## Deney tasarımı

1. Tam tekrarlar kaldırılır; carat/x/y/z alanlarında fiziksel olarak anlamsız sıfır veya negatif kayıtlar çıkarılır.
   Bu kararlar test sonuçlarına göre belirlenmez.
2. Aynı X satırlarının hash'i grup kimliğidir. `StratifiedGroupKFold(5)` ilk ayrımı yaklaşık %80 eğitim,
   %20 test yapar. Aynı grup iki tarafa geçmez; sınıf oranları yaklaşık korunur.
3. Eğitimde ayrı bir `StratifiedGroupKFold(5)` oluşturulur. Regresyonda da aynı indeksler kullanılır.
4. Sayısal alanlar: eğitim medyanıyla doldurma, eğitimden öğrenilen %0,5-%99,5 sınırlarına kırpma,
   StandardScaler. Kategorik alanlar: mod ve OneHotEncoder. Tümü Pipeline içindedir.
   Ölçekleyici yalnız sayısal sütunları standartlaştırır; one-hot göstergeler 0/1 kalır.
5. Sınıflandırma: en sık sınıf baseline, Random Forest, ANN (32), ANN (64,32).
   Seçim yalnız CV macro-F1 ile yapılır. Çok sınıflı dengesiz hedefte macro-F1 her sınıfa eşit ağırlık verir.
6. ANN: ReLU, Adam, alpha=0.001, öğrenme hızı 0.001, en fazla 160 epoch, erken durdurma,
   eğitim verisinden %15 iç doğrulama, iyileşme bekleme 15 epoch. İç doğrulama, dış test değildir.
   Erken durdurmanın iç metriği sklearn varsayılan accuracy; mimari karşılaştırmasının dış CV metriği macro-F1'dir.
7. Regresyon: ortalama baseline, doğrusal regresyon, Random Forest Regressor. Seçim CV RMSE ile.
8. Seçilen ayarlar değiştirilmeden tüm eğitim verisine fit edilir. Testte yalnız son raporlama yapılır.
   Diğer adayların test ölçümleri de şeffaf son karşılaştırma için kaydedilir, seçimde kullanılmaz.
9. Kümeleme: yalnız eğitim X'i ile K-Means, k=2..8, n_init=10. Aynı sabit 3000 eğitim satırında en yüksek
   silhouette seçilir; dirsek grafiği destekleyicidir. Test X'ine yalnız küme ataması yapılır.
   PCA yalnız gösterim içindir; K-Means PCA düzleminde eğitilmez.

## Dosyalar

- `src/train.py`: yeniden üretilebilir uçtan uca deney.
- `proje.ipynb`: Colab defteri.
- `results/classification_metrics.csv`: CV ve eğitim/test accuracy, macro precision/recall/F1.
- `results/regression_metrics.csv`: CV RMSE, eğitim/test MAE/MSE/RMSE/R²/MAPE.
- `results/confusion_*.csv`: satır gerçek sınıf, sütun tahmin sınıfı.
- `results/cv_*.csv`: 5 katın ayrı skorları; std katlar arası değişkenliktir, güven aralığı değildir.
- `results/cluster_profiles.csv`: yalnız girdilerle küme profilleri.
- `results/split_indices.csv`: kaynak satır numaraları (0 tabanlı) ve bölünme.
- `results/*_test_predictions.csv`: test tahminleri; metrikler yeniden denetlenebilir.
- `CALISMA_NOTLARI.md` ve `SONUCLAR.pdf`: el yazısı rapor hazırlamak için sonuçlar, açıklama soruları ve savunma notları.

## Sınırlılıklar

Kesim ile geometrik ölçüler ilişkili olduğundan bu, ölçümlerden kesim etiketini yeniden tahmin etme görevidir.
Gerçek dünyada ölçümler tahmin anında mevcut olmalıdır. Rastgele grup bölmesi yeni zaman veya yeni satıcı
genellemesini ölçmez. Hedeflerin hiçbiri girdilere katılmaz. Kuyrukların kırpılması uç fiyatlardaki doğruluğu
azaltabilir. Karat ve boyutların birbiriyle güçlü ilişkisi, kümelemede boyutun etkisini büyütür; one-hot ve
sayısal blokların ağırlıkları farklı seçilse kümeler değişebilir. Küme etiketleri gerçek kalite sınıfları değildir.

## Teslim

Kodları erişilebilir GitHub deposuna yükleyin, gerçek depo bağlantısını raporun sonuna yazın.
Hazır çalışma notlarını doğrudan kopyalamak yerine bulguları kendi cümlelerinizle açıklayın.
El yazısını tek PDF'e tarayın, sayfaları numaralayın, asılları ayrıca teslim edin.
Dosya adı: `OgrenciNo_Ad_Soyad_ML_F26.pdf`.

## Kaynaklar

1. https://ggplot2.tidyverse.org/reference/diamonds.html
2. https://github.com/mwaskom/seaborn-data
3. https://scikit-learn.org/stable/

Yapay zekâ desteği: kod ve öğrenme materyallerinin hazırlanmasında araç desteği kullanılmıştır.
Öğrenci kodu çalıştırmalı, sonuçları incelemeli ve sözlü olarak açıklayabilmelidir.
