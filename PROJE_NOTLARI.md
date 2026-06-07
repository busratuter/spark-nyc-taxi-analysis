# Proje Notları — Yöntem ve Kararlar

Bu belge, projedeki teknik kararların gerekçelerini, uygulanan adımları ve
karşılaşılan sorunların çözümlerini belgeler. README hızlı bir genel bakış
sunarken, bu dosya "neyi neden yaptık?" sorusunun ayrıntılı cevabıdır.

**Konu:** NYC sarı taksi yolculuklarında ücret tahmini (regresyon)
**Motor:** Apache Spark 4.1.2 (PySpark), yerel mod `local[*]`

---

## 1. Neden Spark?

| Kriter | Hadoop (MapReduce) | Spark (seçilen) |
|---|---|---|
| Kurulum | HDFS + YARN + Java; karmaşık | `pip install pyspark` + Java |
| Hız | Her adımda diske yazar (I/O) | Bellek içi (in-memory), ~10–100x hızlı |
| ML kütüphanesi | Ayrı (Mahout) | MLlib dahili (regresyon, K-Means...) |
| Kod | Java, çok satır | Python (PySpark), kısa |

Spark, Hadoop ekosisteminin depolama katmanı (HDFS) üzerinde çalışabilen, veriyi
bellekte işleyen bir hesaplama motorudur ve MapReduce'un disk tabanlı yavaşlığını
giderir. Bu projede veri tek makinede `local[*]` modunda, tüm CPU çekirdekleri
paralel kullanılarak işlenmiştir.

**Temel kavramlar:** `SparkSession` Spark'a giriş noktasıdır. `DataFrame` satır/sütunlu
dağıtık bir tablodur; SQL gibi sorgulanır ve milyonlarca satıra ölçeklenir. Spark
**lazy evaluation** kullanır: dönüşümler (transformations) hemen çalışmaz, bir
`.count()` / `.show()` gibi **eylem (action)** çağrıldığında tetiklenir.

---

## 2. Veri Seti

- **Kaynak:** NYC TLC (Taxi & Limousine Commission) — resmî açık veri.
- **Dosya:** `yellow_tripdata_2023-01.parquet` (Ocak 2023, ~45 MB).
- **Format:** Parquet — sütun temelli, sıkıştırılmış; CSV'den çok daha hızlı okunur
  ve şema gömülü gelir.
- **Boyut:** 3.066.766 satır, 19 sütun.
- **Bölge isimleri:** `taxi_zone_lookup.csv` (LocationID → Borough/Zone) ile JOIN edildi.

**Önemli sütunlar:** `trip_distance` (mil), pickup/dropoff zaman damgaları,
`passenger_count`, `PULocationID` (kalkış bölgesi), `payment_type` (ödeme),
ve hedef değişken `fare_amount` (taksimetre ücreti).

---

## 3. Ortam Kurulumu

1. `brew install openjdk@17` — PySpark yalnızca Python arayüzüdür; asıl motor JVM
   üzerinde çalışır ve Spark 4.x, Java 17+ gerektirir.
2. `pip install pyspark pandas matplotlib scikit-learn pyarrow` — motor + grafik.
3. Veri NYC TLC CloudFront adresinden `curl` ile indirildi.

---

## 4. Veri Ön İşleme

Kirli veri modelin hatasını (bias) ve kararsızlığını (variance) artırır. Gerçek
dünya verisi her zaman hatalı kayıtlar içerdiğinden, temizleme adımı doğruluk için
kritiktir.

### 4a. Türetilen öznitelikler (feature engineering)

- `trip_duration_min` = (bırakış − alış) süresi, dakika.
- `pickup_hour` = günün saati (0–23) — talep saate göre değişir.
- `is_weekend` = hafta sonu bayrağı (0/1).
- `avg_speed_mph` = mesafe / süre — mantıksız kayıtları yakalamak için.

### 4b. Temizlenen aykırı/hatalı kayıtlar ve gerekçeleri

| Filtre | Gerekçe |
|---|---|
| `fare_amount` 2.5–300 $ | Negatif/0 ücret (iade/hata) ve uç değerler anlamsız |
| `trip_distance` 0.1–100 mil | 0 mil = iptal; 100+ mil = GPS hatası |
| `trip_duration_min` 1–180 dk | Negatif süre veya 3 saatten uzun anomali |
| `passenger_count` 1–6 | 0 yolcu veya 6+ veri girişi hatası |
| `avg_speed_mph` 1–80 | Şehir içi taksi 80 mph (≈130 km/s) üzeri olamaz |
| `dropna(...)` | Eksik (null) değerli satırlar modeli bozar |

### 4c. Sonuç

- Temizlik öncesi: **3.066.766** satır
- Temizlik sonrası: **2.870.384** satır (%93.6 kaldı)
- Atılan: **196.382** satır (%6.4) — hatalı/aykırı/eksik kayıtlar
- Temiz veride ücret: ortalama **18.49 $**, std **16.72 $**, min 2.80 $, max 300 $.

---

## 5. Modelleme — Linear Regression

- **Hedef:** `fare_amount`. **Öznitelikler:** mesafe, süre, saat, yolcu sayısı, hafta sonu.
- **Ölçekleme (StandardScaler):** öznitelikler farklı birimlerde (mil vs dakika)
  olduğundan, gradient descent ve regularization'ın düzgün çalışması için standardize edildi.
- **Eğitim/Test ayrımı:** %80 / %20 (seed=42) — modelin görmediği veride başarısını
  ölçmek ve overfitting'i kontrol etmek için.

### Kapsanan kavramlar

- **Gradient Descent:** Spark, kaybı (loss) L-BFGS ile minimize eder.
  `objectiveHistory` ile iterasyon–kayıp yakınsama eğrisi çizildi.
- **Regularization:** OLS / Ridge (L2) / Lasso (L1) / ElasticNet karşılaştırması.
  L1 bazı katsayıları sıfırlar (öznitelik seçimi); L2 katsayıları küçültür.
- **Bias–Variance:** Küçük örneklem + yüksek dereceli polinom ile `regParam`
  taraması, klasik U eğrisini verir (sol: yüksek varyans/aşırı öğrenme,
  sağ: yüksek bias/eksik öğrenme).
- **Metrikler:** RMSE, MAE, R².

### Sonuç

Test kümesinde **R² = 0.948**, MAE = **1.28 $**, RMSE = **3.79 $**. En etkili
öznitelikler mesafe ve süredir.

---

## 6. Karşılaşılan Sorunlar ve Çözümleri

1. **Java yokluğu** — Spark JVM olmadan başlamaz. `brew install openjdk@17` ile çözüldü.
2. **`TIMESTAMP_NTZ` cast hatası** — Spark 4'te zaman damgaları `timestamp_ntz`
   tipinde gelir ve doğrudan `long`'a çevrilemez. Önce `cast("timestamp")`,
   sonra `cast("long")` ile süre farkı hesaplandı.
3. **Pandas sürüm uyumu** — `toPandas()` pandas ≥ 2.2 gerektirir; sürüm yükseltildi.

---

## 7. Ek ML Analizleri

### 7.1 K-Means — Yolculuk Segmentasyonu

- **Amaç:** Gözetimli ücret tahmininin yanında, etiketsiz veriyi anlamak için
  gözetimsiz bir yöntem uygulamak.
- **Yöntem:** mesafe + süre + ücret + hız → StandardScaler → Elbow ile k=4 → KMeans.
- **Sonuç:** 4 segment (kısa şehir-içi / orta / uzun / havalimanı). Havalimanı
  kümesinin ortalama ücreti **~$71.67**, JFK sabit tarifesi **$70** ile neredeyse
  birebir örtüştü — model, etiket verilmeden bu iş kuralını yalnızca veriden çıkardı.

### 7.2 Decision Tree / Random Forest — Yüksek Bahşiş

- **Hedef:** bahşiş ≥ %20 mü (1/0)? `impurity = entropy`.
- **Veri inceliği:** bahşiş yalnızca kredi kartı ödemelerinde kayıtlıdır; nakitte 0
  görünür. Yanlılığı önlemek için yalnızca kart ödemeleri alındı.
- **Sonuç:** Decision Tree AUC = 0.57, Random Forest AUC = 0.60, accuracy ~%75.
- **Dengesiz sınıf notu:** veride zaten %75.5 "yüksek bahşiş" olduğundan, %75
  doğruluk büyük ölçüde çoğunluk tahminidir. Gerçek ayırt etme gücünü AUC gösterir.
  Bahşiş büyük ölçüde kişisel/rastgele olduğundan yolculuk özelliklerinden zor tahmin
  edilir; en etkili öznitelik ücrettir.

### 7.3 Karar ağacı görselleştirme notu

Spark'ın sığ (depth-3) ağacı, dengesiz sınıf nedeniyle tek düğüme çöktü (her örneğe
"yüksek" dedi). Entropi ile dallanan bir ağaç görselleştirmesi için sınıflar
dengelenip (`class_weight='balanced'`) scikit-learn ile sığ entropi ağacı çizildi;
her düğümde entropy değeri görünür (figür 17).

---

## 8. Spark Arayüzü ve PySpark

- Spark bir kütüphane değil, JVM üzerinde çalışan dağıtık hesaplama motorudur.
- **PySpark**, motoru Python'dan süren API'dir (`pip install pyspark`).
- **Spark Web UI** → http://localhost:4040 (Jobs / Stages / DAG / SQL / Executors);
  Spark çalışırken otomatik açılır. `src/spark_ui_demo.py` veya defter ile gösterilir.
- Üç kullanım yolu: script, Jupyter Notebook (canlı), Web UI (izleme).

---

## 9. Üretilen Çıktılar

- `output/figures/` → 17 grafik (tanımlayıcı + regresyon + K-Means + sınıflandırma + ağaç).
- `output/tables/` → CSV özet tablolar + `karar_agaci_kurallar.txt`.
- `output/results.json` → tüm metrikler tek dosyada birleşir.
- `output/RAPOR.md` → sonuç raporu.

---

## 10. Kod Organizasyonu

- `src/common.py` → ortak SparkSession + `load_and_clean()` + sonuç kaydı; temizleme
  ve feature kodu tek yerde durur (kod tekrarı yok).
- `01_data_prep_analysis.py` (DataFrame + SQL) · `02_regression_fare.py` (regresyon) ·
  `03_kmeans_segmentation.py` (K-Means) · `04_decision_tree_tip.py` (DT/RF).
- Her script bağımsız çalışır, aynı temiz veriyi `common`'dan alır ve metriklerini
  ortak `results.json` dosyasına ekler.
- `notebooks/NYC_Taksi_Spark.ipynb` → adım adım çalıştırılabilir defter.
