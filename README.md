# NYC Taksi Ücret Tahmini — Apache Spark

NYC sarı taksi (Yellow Taxi) verisi üzerinde **Apache Spark (PySpark)** ile uçtan uca
büyük veri işleme ve makine öğrenmesi. ~3 milyon yolculuk kaydı temizlenir, analiz
edilir ve **Linear Regression** ile taksi ücreti tahmin edilir. Ayrıca K-Means
segmentasyonu ve Decision Tree / Random Forest sınıflandırması içerir.

## Öne Çıkanlar

- **3.066.766** ham satır → temizlik sonrası **2.870.384** satır; tüm akış yerel modda **~43 sn**.
- Linear Regression: **R² = 0.948**, MAE = **1.28 $**, RMSE = **3.79 $** (test kümesi).
- Gradient descent yakınsaması, regularization (L1/L2/ElasticNet) ve bias–variance
  dengesi gerçek veri üzerinde gösterildi.
- **K-Means** ile 4 yolculuk segmenti — havalimanı kümesinin ortalama ücreti
  (~$71.67) JFK sabit tarifesine ($70) denk geldi.
- **Decision Tree / Random Forest** ile yüksek bahşiş sınıflandırması (entropy, AUC ~0.60).

## Teknoloji

- Apache Spark 4.1.2 (PySpark), yerel mod `local[*]`
- Python 3, pandas, scikit-learn, matplotlib, pyarrow
- Java 17 (Spark çalışma zamanı)

## Proje Yapısı

```
big-data-project/
├── README.md                  → bu dosya
├── PROJE_NOTLARI.md           → yöntem, kararların gerekçeleri, karşılaşılan sorunlar
├── data/
│   └── taxi_zone_lookup.csv   → bölge isimleri (LocationID → Borough/Zone)
├── src/
│   ├── common.py                 → ortak: SparkSession + veri yükle/temizle + sonuç kaydı
│   ├── 01_data_prep_analysis.py  → DataFrame + Spark SQL: temizlik ve özet analizler
│   ├── 02_regression_fare.py     → regresyon (gradient descent, regularization, bias-variance)
│   ├── 03_kmeans_segmentation.py → K-Means yolculuk segmentasyonu
│   ├── 04_decision_tree_tip.py   → Decision Tree / Random Forest
│   └── spark_ui_demo.py          → Spark Web UI demosu
├── notebooks/
│   └── NYC_Taksi_Spark.ipynb     → adım adım çalıştırılabilir defter
├── output/
│   ├── figures/   → 17 grafik (PNG)
│   ├── tables/    → özet CSV tablolar + karar ağacı kuralları
│   ├── results.json → tüm metrikler tek dosyada
│   └── RAPOR.md   → sonuç raporu
└── presentation/  → sunum dosyaları
```

## Veri Seti

Veri **NYC TLC (Taxi & Limousine Commission)** açık verisidir. Ham yolculuk dosyaları
boyutları nedeniyle bu depoya dahil edilmemiştir (`.gitignore`). Yalnızca küçük
`taxi_zone_lookup.csv` depoda yer alır.

Veriyi indirmek için:

```bash
curl -L -o data/yellow_tripdata_2023-01.parquet \
  https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet
```

- **Dosya:** `yellow_tripdata_2023-01.parquet` (Ocak 2023, ~45 MB)
- **Format:** Parquet — sütun temelli, sıkıştırılmış; şema gömülü gelir
- **Boyut:** 3.066.766 satır, 19 sütun
- **Hedef değişken:** `fare_amount` (taksimetre ücreti)

## Kurulum

```bash
# Java 17 (macOS / Homebrew örneği)
brew install openjdk@17
export JAVA_HOME=/opt/homebrew/opt/openjdk@17
export PATH=$JAVA_HOME/bin:$PATH

# Python bağımlılıkları
pip install pyspark pandas matplotlib scikit-learn pyarrow
pip install notebook   # defter için (opsiyonel)
```

## Çalıştırma

Her script bağımsızdır; ortak temizlik `common.py` içindedir ve tüm metrikler
`output/results.json` altında toplanır.

```bash
python3 src/01_data_prep_analysis.py   # temizlik + Spark SQL özet analizler
python3 src/02_regression_fare.py      # regresyon (ücret tahmini)
python3 src/03_kmeans_segmentation.py  # K-Means segmentasyon
python3 src/04_decision_tree_tip.py    # Decision Tree / Random Forest
```

Spark Web UI (Jobs / Stages / DAG / SQL / Executors) için:

```bash
python3 src/spark_ui_demo.py   # ardından http://localhost:4040
# veya: jupyter notebook notebooks/NYC_Taksi_Spark.ipynb
```

## Sonuçlar

| Model | Metrik | Değer |
|---|---|---|
| Linear Regression | R² (test) | 0.948 |
| Linear Regression | MAE (test) | 1.28 $ |
| Linear Regression | RMSE (test) | 3.79 $ |
| K-Means | Segment sayısı | 4 |
| Decision Tree | AUC / Accuracy | 0.57 / 0.75 |
| Random Forest | AUC / Accuracy | 0.60 / 0.76 |

Detaylı rapor için bkz. [output/RAPOR.md](output/RAPOR.md); yöntem ve karar
gerekçeleri için bkz. [PROJE_NOTLARI.md](PROJE_NOTLARI.md).
