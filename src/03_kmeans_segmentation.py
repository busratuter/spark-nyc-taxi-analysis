# -*- coding: utf-8 -*-
"""
03 — K-MEANS: YOLCULUK SEGMENTASYONU (gözetimsiz öğrenme)
=========================================================
Etiketsiz veriyi benzerliğe göre kümelere ayırır.
  - Elbow yöntemi ile K seçimi (+ silhouette)
  - k=4 ile final model, küme profilleri (yorumlanabilirlik)
Çıktı: figür 11-13, results.json (kmeans_*).
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from common import get_spark, load_and_clean, save_results, banner, FIG, TAB

plt.rcParams.update({"figure.dpi": 120, "font.size": 11, "axes.grid": True})
spark = get_spark("03-KMeans")
df = load_and_clean(spark)

KF = ["trip_distance", "trip_duration_min", "fare_amount", "avg_speed_mph"]
asm = VectorAssembler(inputCols=KF, outputCol="kraw")
kdata = asm.transform(df)
ksc = StandardScaler(inputCol="kraw", outputCol="features", withMean=True, withStd=True).fit(kdata)
kdata = ksc.transform(kdata).select("features", *KF).cache()

# --- Elbow ile K seçimi ---
banner("Elbow yöntemi (k=2..7)")
elbow = []
for k in range(2, 8):
    km = KMeans(k=k, seed=42, featuresCol="features").fit(kdata)
    cost = km.summary.trainingCost
    sil = ClusteringEvaluator(featuresCol="features").evaluate(km.transform(kdata))
    elbow.append({"k": k, "wssse": round(cost, 1), "silhouette": round(sil, 4)})
    print(f"   k={k}: WSSSE={cost:,.0f}  silhouette={sil:.3f}")
save_results({"kmeans_elbow": elbow})
plt.figure(figsize=(7, 4.3))
plt.plot([e["k"] for e in elbow], [e["wssse"] for e in elbow], "o-", color="#4C72B0")
plt.xlabel("Küme sayısı (k)"); plt.ylabel("Küme-içi hata (WSSSE)")
plt.title("Elbow Yöntemi — Optimum K Seçimi")
plt.tight_layout(); plt.savefig(f"{FIG}/11_kmeans_elbow.png"); plt.close()

# --- Final model (k=4) ---
K = 4
banner(f"Final K-Means (k={K})")
km = KMeans(k=K, seed=42, featuresCol="features").fit(kdata)
clustered = km.transform(kdata)
sil = ClusteringEvaluator(featuresCol="features").evaluate(clustered)
print(f"Silhouette skoru (k={K}): {sil:.3f}")

prof = (clustered.groupBy("prediction")
        .agg(F.count("*").alias("adet"),
             F.round(F.mean("trip_distance"), 2).alias("ort_mesafe"),
             F.round(F.mean("trip_duration_min"), 1).alias("ort_sure_dk"),
             F.round(F.mean("fare_amount"), 2).alias("ort_ucret"),
             F.round(F.mean("avg_speed_mph"), 1).alias("ort_hiz"))
        .orderBy("prediction")).toPandas()
prof_sorted = prof.sort_values("ort_mesafe").reset_index(drop=True)
etiketler = ["Kısa şehir-içi", "Orta mesafe", "Uzun mesafe", "Çok uzun/havalimanı"]
label_map = {int(prof_sorted.loc[i, "prediction"]): etiketler[i] for i in range(len(prof_sorted))}
prof["segment"] = prof["prediction"].map(label_map)
prof.to_csv(f"{TAB}/kmeans_profil.csv", index=False)
print(prof.to_string(index=False))
save_results({"kmeans_k": K, "kmeans_silhouette": round(sil, 4),
              "kmeans_profiles": prof.to_dict(orient="records")})

# --- Grafikler ---
colors = ["#4C72B0", "#C44E52", "#55A868", "#8172B3", "#CCB974", "#64B5CD"]
samp = clustered.select("prediction", *KF).sample(False, 0.004, seed=3).limit(6000).toPandas()
plt.figure(figsize=(7.5, 5))
for c in sorted(samp["prediction"].unique()):
    sub = samp[samp["prediction"] == c]
    plt.scatter(sub["trip_distance"], sub["fare_amount"], s=8, alpha=.4,
                color=colors[c % len(colors)], label=f"Küme {c}: {label_map[c]}")
plt.xlabel("Mesafe (mil)"); plt.ylabel("Ücret ($)")
plt.title(f"K-Means Yolculuk Segmentleri (k={K})"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/12_kmeans_segmentler.png"); plt.close()

plt.figure(figsize=(8, 4.3))
pp = prof.sort_values("prediction")
xlab = [f"K{int(r.prediction)}\n{r.segment}" for r in pp.itertuples()]
plt.bar(xlab, pp["adet"], color=[colors[int(c) % len(colors)] for c in pp["prediction"]])
for i, (a, u) in enumerate(zip(pp["adet"], pp["ort_ucret"])):
    plt.text(i, a, f"{a:,}\n~${u}".replace(",", "."), ha="center", va="bottom", fontsize=9)
plt.ylabel("Yolculuk sayısı"); plt.title("Segment Büyüklükleri ve Ortalama Ücret")
plt.tight_layout(); plt.savefig(f"{FIG}/13_kmeans_profil.png"); plt.close()
print("K-Means grafikleri kaydedildi (11-13).")
spark.stop()
