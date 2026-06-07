# Sonuç Raporu — NYC Taksi Ücret Tahmini (Apache Spark)

**Ders:** Büyük Veri · **Motor:** Apache Spark 4.1.2 (PySpark) · **Çalışma süresi:** 43.4 sn
**Veri:** NYC Yellow Taxi, Ocak 2023 (NYC TLC açık verisi)

---

## 1. Özet (Executive Summary)

Apache Spark kullanarak **3.066.766 satırlık** NYC sarı taksi yolculuk verisini işledik,
temizledik ve bir **doğrusal regresyon (Linear Regression)** modeli ile taksi ücretini
(`fare_amount`) tahmin ettik. Model, test kümesinde **R² = 0.948** başarıya ulaştı —
yani ücretteki değişimin **%94.8'ini** açıklıyor. Ortalama mutlak hata yalnızca
**1.28 $**. Süreç boyunca gradient descent yakınsaması, regularization (L1/L2/ElasticNet)
ve bias-variance dengesi kavramları gerçek veri üzerinde gösterildi. Ek olarak
**K-Means** ile 4 yolculuk segmenti (kısa şehir-içi → havalimanı) çıkarıldı ve
**Decision Tree / Random Forest** ile yüksek bahşiş sınıflandırması yapıldı.

---

## 2. Veri ve İşleme Hacmi

| Metrik | Değer |
|---|---|
| Ham satır sayısı | **3.066.766** |
| Sütun sayısı | 19 |
| Temizlik sonrası | **2.870.384** (%93.6 kaldı) |
| Atılan hatalı/aykırı kayıt | 196.382 (%6.4) |
| Eğitim / Test | 2.295.741 / 574.643 |
| Ortalama ücret | 18.49 $ (std 16.72) |

**Veri temizleme** kritik bir adımdı: negatif ücretler, sıfır mesafeli iptaller,
imkânsız hızlar (>80 mph) ve eksik kayıtlar atıldı. (Detay: `PROJE_NOTLARI.md` §4)

---

## 3. Tanımlayıcı Bulgular (DataFrame / Spark SQL)

- **En yoğun saat:** Saat **18:00** (akşam zirvesi) — 202.771 yolculuk.
- **En çok kalkış bölgesi:** **Manhattan** (açık ara birinci).
- **Ödeme:** Yolculukların büyük çoğunluğu **kredi kartı** ile yapılıyor.
- **Mesafe ↔ ücret** ilişkisi neredeyse **doğrusal** → regresyon için ideal.
- Grafikler: `output/figures/01_saate_gore.png`, `02_bolgeye_gore.png`,
  `03_odeme_tipi.png`, `04_mesafe_ucret.png`.

---

## 4. Model: Linear Regression

**Öznitelikler:** `trip_distance`, `trip_duration_min`, `pickup_hour`,
`passenger_count`, `is_weekend` → StandardScaler ile ölçeklendi.

### 4.1 Başarı Metrikleri (test kümesi)
| Metrik | Değer | Anlamı |
|---|---|---|
| **R²** | **0.9484** | Ücretin %94.8'i açıklanıyor |
| RMSE | 3.79 $ | Tipik hata büyüklüğü |
| MAE | 1.28 $ | Ortalama mutlak sapma |

### 4.2 Öznitelik Önemi (standardize katsayılar)
| Öznitelik | Katsayı | Yorum |
|---|---|---|
| **trip_distance** | **+13.25** | Ücreti **en çok** belirleyen faktör |
| trip_duration_min | +3.56 | İkinci en önemli (trafikte geçen süre) |
| passenger_count | +0.05 | Çok küçük etki |
| pickup_hour | −0.01 | Neredeyse etkisiz |
| is_weekend | −0.00 | Etkisiz |

> **Yorum:** Taksimetre mantığıyla uyumlu — ücret esas olarak **mesafe + süre**.
> Model formülü ≈ `ücret ≈ 18.49 + 13.25·(ölçekli mesafe) + 3.56·(ölçekli süre)`.

### 4.3 Gradient Descent
Spark, kaybı **L-BFGS** ile minimize etti. Kayıp **13 iterasyonda** 0.50 → 0.025'e
düştü ve yakınsadı (`05_gradient_descent.png`).

---

## 5. Regularization (L1 / L2 / ElasticNet)

| Model | regParam | Test RMSE | R² | Sıfır olmayan katsayı |
|---|---|---|---|---|
| **OLS** | 0.0 | **3.793** | 0.9484 | 5 / 5 |
| Ridge (L2) | 0.3 | 3.806 | 0.9481 | 5 / 5 |
| Lasso (L1) | 0.3 | 3.808 | 0.9481 | **2 / 5** |
| ElasticNet | 0.3 | 3.804 | 0.9482 | 2 / 5 |

**Çıkarım:** Veri **doğrusal ve bol** olduğu için (2.9M satır) düzenlileştirme
modeli iyileştirmedi; en iyi sonuç sade OLS'te. Ancak **Lasso (L1)** zayıf 3 özniteliğin
katsayısını **sıfırladı** → otomatik **öznitelik seçimi** yaptı. Bu, L1'in
karakteristik davranışını canlı olarak gösteriyor. (`09_regularization.png`)

---

## 6. Bias–Variance Dengesi

Kavramı net göstermek için **bilerek küçük bir örneklem** (240 eğitim satırı) +
yüksek dereceli polinom öznitelikler kullandık ve `regParam`'ı taradık:

| regParam | Eğitim RMSE | Test RMSE | Durum |
|---|---|---|---|
| 0.0 | 0.80 | 7.53 | **Aşırı öğrenme** (yüksek varyans) |
| 0.05 | 0.81 | 6.98 | ↓ |
| **1.0** | 1.29 | **6.17** | **En iyi denge** ✓ |
| 5.0 | 2.55 | 7.33 | ↑ |
| 20.0 | 4.67 | 8.89 | **Eksik öğrenme** (yüksek bias) |

Sonuç klasik **U eğrisi** (`10_bias_variance.png`): az düzenlileştirme → ezberleme
(varyans yüksek); çok düzenlileştirme → basitleşme (bias yüksek). En iyi nokta ortada.

> **Büyük veri dersi:** Ana modelde (2.9M satır) bu sorun yaşanmadı — **bol veri,
> varyansı doğal olarak düşürür.** Bias-variance sorunu özellikle **az veride** kritiktir.

---

## 7. Ek ML Analizleri (K-Means, Decision Tree, Random Forest)

### 7.1 K-Means — Yolculuk Segmentasyonu
Mesafe, süre, ücret ve hız özellikleriyle (standardize) K-Means uygulandı. Elbow
yöntemiyle **k=4** seçildi (silhouette = 0.586). Bulunan 4 segment:

| Segment | Yolculuk | Ort. mesafe | Ort. süre | Ort. ücret |
|---|---|---|---|---|
| Kısa şehir-içi | 1.747.780 | 1.34 mi | 8.2 dk | 9.82 $ |
| Orta mesafe | 693.174 | 3.26 mi | 20.3 dk | 20.63 $ |
| Uzun mesafe | 262.516 | 8.48 mi | 22.8 dk | 36.83 $ |
| Çok uzun/havalimanı | 166.914 | 18.03 mi | 43.6 dk | 71.67 $ |

> Havalimanı segmentinin ort. ücreti **71.67 $ ≈ JFK sabit ücreti (70 $)**. Model
> etiketsiz veriden gerçek bir iş kuralını keşfetti. (figürler 11–13)

### 7.2 Decision Tree / Random Forest — Yüksek Bahşiş Tahmini
Hedef: bahşiş ≥ %20 mü? **Yalnızca kredi kartı** ödemeleri (2.341.934 yolculuk; nakit
bahşiş kayıtlı değil). impurity = **entropy**.

| Model | Accuracy | AUC | F1 |
|---|---|---|---|
| Decision Tree | 0.7549 | 0.5747 | 0.6499 |
| Random Forest | 0.7561 | **0.6038** | 0.6528 |

**Önemli ders (dengesiz sınıf):** Veride zaten **%75.5** 'yüksek bahşiş' var; bu yüzden
%75 doğruluk aslında çoğunluk tahmininden ibarettir (confusion matrix'te model
neredeyse her şeyi 'yüksek' diyor). Gerçek ayırt etme gücünü **AUC (~0.60)** gösterir →
bahşiş, yolculuk özelliklerinden zor tahmin edilir (kişisel davranış). En etkili
öznitelik **ücret tutarı** (RF önem: ücret 0.50, mesafe 0.21, süre 0.19). Karar ağacı
çizimi (figür 17) entropi ile bölünmeyi gösterir.

### 7.3 Spark Arayüzü ve PySpark
Spark bir kütüphane değil, **JVM üzerinde çalışan dağıtık bir motordur**; **PySpark**
onu Python'dan kullandıran kütüphane/arayüzdür. Spark çalışırken **Web UI**
(http://localhost:4040) otomatik açılır (Jobs, Stages, DAG, SQL, Executors). Projeyi
Python script'leri ve **Jupyter Notebook** (`notebooks/NYC_Taksi_Spark.ipynb`) ile
çalıştırabiliriz; `src/spark_ui_demo.py` Web UI'yı açık tutarak demoyu kolaylaştırır.

---

## 8. Sınav Konularıyla Eşleşme

| Konu | Projede karşılığı |
|---|---|
| Büyük Veri 4V | Volume (3M satır), Variety (19 sütun), Veracity (temizlik), Velocity (akış verisi) |
| Hadoop / MapReduce / Spark | Spark seçimi + karşılaştırma; `local[*]` paralel işleme |
| DataFrames / Context | `SparkSession`, DataFrame API, Spark SQL |
| Ön/son işleme | Temizlik, feature engineering, ölçekleme |
| Gradient Descent | L-BFGS yakınsama eğrisi |
| Regularization | OLS / Ridge / Lasso / ElasticNet |
| Bias / Variance | U-eğrisi deneyi |
| K-Means, Decision Tree, Random Forest | **Uygulandı** (bölüm 7) |
| SVM, NoSQL | Kavramsal slayt |

---

## 9. Sonuç

Apache Spark ile milyonlarca satırlık gerçek bir veri setini uçtan uca işleyip
**4 farklı ML yöntemi** uyguladık: yüksek başarılı (R²=0.948) ücret tahmini (regresyon),
yolculuk segmentasyonu (K-Means) ve yüksek bahşiş tahmini (Decision Tree / Random
Forest). Proje; büyük veri işleme, makine öğrenmesi ve modelin teorik temellerini
(gradient descent, regularization, bias-variance, entropi, dengesiz sınıf) **gerçek
veri üzerinde** somutlaştırdı.

**Üretilen dosyalar:** `src/*.py` (Spark kodu + sunum/notebook üreticileri),
`notebooks/NYC_Taksi_Spark.ipynb` (canlı demo), `output/figures/` (17 grafik),
`output/tables/` (CSV'ler), `output/results.json` (tüm metrikler tek dosyada),
`presentation/` (23 slaytlık sunum).
