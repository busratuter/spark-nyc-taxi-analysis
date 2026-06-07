# -*- coding: utf-8 -*-
"""
01 — VERİ HAZIRLIK + TANIMLAYICI ANALİZ (DataFrames + Spark SQL)
================================================================
Yükleme, temizlik ve "iş zekâsı" özet analizleri:
  - En yoğun saatler ve saate göre ortalama ücret
  - Bölgeye (borough) göre talep (zone lookup ile JOIN)
  - Ödeme tipi dağılımı
  - Mesafe ↔ ücret ilişkisi
Çıktı: figür 01-04, results.json (genel + tanımlayıcı metrikler).
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from common import get_spark, load_and_clean, save_results, banner, FIG, TAB, DATA, ZONES

plt.rcParams.update({"figure.dpi": 120, "font.size": 11, "axes.grid": True})
spark = get_spark("01-DataPrep-Analiz")

# ---- Yükleme + temizlik (ortak modül) ----
banner("1) Yükleme + temizlik")
raw = spark.read.parquet(DATA)
n_raw, n_col = raw.count(), len(raw.columns)
df = load_and_clean(spark)
n_clean = df.count()
print(f"Ham: {n_raw:,}  ->  Temiz: {n_clean:,}  ({n_raw-n_clean:,} aykırı/eksik atıldı)")
st = df.select(F.mean("fare_amount").alias("m"), F.stddev("fare_amount").alias("s")).first()
save_results({"spark_version": spark.version, "rows_raw": n_raw, "n_columns": n_col,
              "rows_clean": n_clean, "rows_dropped": n_raw - n_clean,
              "fare_mean": round(st["m"], 2), "fare_std": round(st["s"], 2)})

banner("2) Tanımlayıcı analizler (Spark SQL) + grafikler")
df.createOrReplaceTempView("trips")

# 2a) Saate göre yolculuk + ortalama ücret
by_hour = spark.sql("""
    SELECT pickup_hour AS saat, COUNT(*) AS yolculuk,
           ROUND(AVG(fare_amount),2) AS ort_ucret, ROUND(AVG(trip_distance),2) AS ort_mesafe
    FROM trips GROUP BY pickup_hour ORDER BY pickup_hour""").toPandas()
by_hour.to_csv(f"{TAB}/saate_gore.csv", index=False)
fig, ax1 = plt.subplots(figsize=(9, 4.5))
ax1.bar(by_hour["saat"], by_hour["yolculuk"], color="#4C72B0", alpha=.75)
ax1.set_xlabel("Günün saati"); ax1.set_ylabel("Yolculuk sayısı", color="#4C72B0")
ax2 = ax1.twinx(); ax2.plot(by_hour["saat"], by_hour["ort_ucret"], color="#C44E52", marker="o")
ax2.set_ylabel("Ortalama ücret ($)", color="#C44E52"); ax2.grid(False)
plt.title("Saate Göre Taksi Talebi ve Ortalama Ücret")
plt.tight_layout(); plt.savefig(f"{FIG}/01_saate_gore.png"); plt.close()
peak = by_hour.loc[by_hour["yolculuk"].idxmax()]

# 2b) Bölgeye göre talep (JOIN)
zones = spark.read.option("header", True).csv(ZONES) \
             .select(F.col("LocationID").cast("int").alias("LocationID"), "Borough")
by_boro = (df.join(zones, df.PULocationID == zones.LocationID, "left")
             .groupBy("Borough").count().orderBy(F.desc("count"))).toPandas()
by_boro.to_csv(f"{TAB}/bolgeye_gore.csv", index=False)
top = by_boro.dropna().head(6)
plt.figure(figsize=(8, 4.2)); plt.bar(top["Borough"], top["count"], color="#55A868")
plt.title("Yolculuk Başlangıç Bölgesine Göre Talep (Top 6)")
plt.ylabel("Yolculuk sayısı"); plt.xticks(rotation=20)
plt.tight_layout(); plt.savefig(f"{FIG}/02_bolgeye_gore.png"); plt.close()

# 2c) Ödeme tipi dağılımı
pay_map = {1: "Kredi Kartı", 2: "Nakit", 3: "Ücretsiz", 4: "İtiraz", 5: "Bilinmiyor"}
by_pay = df.groupBy("payment_type").count().orderBy(F.desc("count")).toPandas()
by_pay["odeme"] = by_pay["payment_type"].map(pay_map).fillna("Diğer")
by_pay.to_csv(f"{TAB}/odeme_tipi.csv", index=False)
plt.figure(figsize=(6.5, 4.2)); plt.bar(by_pay["odeme"], by_pay["count"], color="#8172B3")
plt.title("Ödeme Tipi Dağılımı"); plt.ylabel("Yolculuk sayısı"); plt.xticks(rotation=15)
plt.tight_layout(); plt.savefig(f"{FIG}/03_odeme_tipi.png"); plt.close()

# 2d) Mesafe ↔ ücret (örneklem)
samp = df.select("trip_distance", "fare_amount").sample(False, 0.01, seed=42).limit(8000).toPandas()
plt.figure(figsize=(7, 4.5))
plt.scatter(samp["trip_distance"], samp["fare_amount"], s=6, alpha=.25, color="#4C72B0")
plt.xlabel("Mesafe (mil)"); plt.ylabel("Ücret ($)")
plt.title("Mesafe ↔ Ücret İlişkisi (örneklem, ~doğrusal)")
plt.tight_layout(); plt.savefig(f"{FIG}/04_mesafe_ucret.png"); plt.close()

save_results({"peak_hour": int(peak["saat"]), "peak_trips": int(peak["yolculuk"]),
              "top_borough": str(top.iloc[0]["Borough"])})
print(f"En yoğun saat: {int(peak['saat'])}:00 ({int(peak['yolculuk']):,} yolculuk) | "
      f"En çok kalkış: {top.iloc[0]['Borough']}")
print("Grafikler kaydedildi (01-04).")
spark.stop()
