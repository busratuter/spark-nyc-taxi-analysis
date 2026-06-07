# -*- coding: utf-8 -*-
"""
02 — REGRESYON: ÜCRET TAHMİNİ (Linear Regression)
=================================================
Sınav konuları gerçek veride:
  - Gradient Descent  -> L-BFGS yakınsama eğrisi
  - Regularization    -> OLS / Ridge(L2) / Lasso(L1) / ElasticNet
  - Bias-Variance     -> küçük örneklem + polinom + regParam taraması (U eğrisi)
Çıktı: figür 05-10, results.json (regresyon metrikleri).
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler, PolynomialExpansion
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from common import get_spark, load_and_clean, save_results, banner, FIG, TAB

plt.rcParams.update({"figure.dpi": 120, "font.size": 11, "axes.grid": True})
spark = get_spark("02-Regresyon")
df = load_and_clean(spark)

FEATURES = ["trip_distance", "trip_duration_min", "pickup_hour", "passenger_count", "is_weekend"]
LABEL = "fare_amount"
banner("Feature pipeline + train/test ayrımı")
assembler = VectorAssembler(inputCols=FEATURES, outputCol="features_raw")
data = assembler.transform(df.select(*FEATURES, LABEL))
scaler = StandardScaler(inputCol="features_raw", outputCol="features",
                        withMean=True, withStd=True).fit(data)
data = scaler.transform(data).select("features", LABEL).cache()
train, test = data.randomSplit([0.8, 0.2], seed=42)
train.cache(); test.cache()
n_train, n_test = train.count(), test.count()
print(f"Eğitim: {n_train:,}  |  Test: {n_test:,}")

ev_rmse = RegressionEvaluator(labelCol=LABEL, metricName="rmse")
ev_mae = RegressionEvaluator(labelCol=LABEL, metricName="mae")
ev_r2 = RegressionEvaluator(labelCol=LABEL, metricName="r2")
def evaluate(model, name):
    tr, te = model.transform(train), model.transform(test)
    out = {"model": name, "rmse_train": round(ev_rmse.evaluate(tr), 3),
           "rmse_test": round(ev_rmse.evaluate(te), 3),
           "mae_test": round(ev_mae.evaluate(te), 3), "r2_test": round(ev_r2.evaluate(te), 4)}
    print(f"  {name:<22} RMSE(test)={out['rmse_test']:.3f}  MAE={out['mae_test']:.3f}  R²={out['r2_test']:.4f}")
    return out, te

# --- Ana model: OLS, L-BFGS (gradient descent) ---
banner("Ana model (OLS, L-BFGS)")
m_ols = LinearRegression(featuresCol="features", labelCol=LABEL, solver="l-bfgs",
                         maxIter=100, regParam=0.0).fit(train)
ols, pred_te = evaluate(m_ols, "OLS (regParam=0)")
coefs = list(zip(FEATURES, [float(c) for c in m_ols.coefficients]))
save_results({"n_train": n_train, "n_test": n_test, "features": FEATURES,
              "main_model": ols, "intercept": round(float(m_ols.intercept), 3),
              "coefficients": {f: round(c, 3) for f, c in coefs}})
print("Katsayılar:", {f: round(c, 2) for f, c in coefs})

# Grafik 05: gradient descent yakınsama
oh = m_ols.summary.objectiveHistory
plt.figure(figsize=(7, 4.3)); plt.plot(range(len(oh)), oh, marker="o", color="#C44E52")
plt.xlabel("İterasyon"); plt.ylabel("Kayıp (objective / loss)")
plt.title("Gradient Descent (L-BFGS) Yakınsama Eğrisi")
plt.tight_layout(); plt.savefig(f"{FIG}/05_gradient_descent.png"); plt.close()
save_results({"gd_iterations": len(oh), "gd_loss_start": round(oh[0], 4),
              "gd_loss_end": round(oh[-1], 4)})

# Grafik 06: öznitelik önemi
ci = sorted(coefs, key=lambda x: abs(x[1]), reverse=True)
plt.figure(figsize=(7, 4.2))
plt.barh([f for f, _ in ci][::-1], [abs(c) for _, c in ci][::-1], color="#4C72B0")
plt.xlabel("|Standartlaştırılmış katsayı|"); plt.title("Öznitelik Önemi — Ücreti Ne Belirliyor?")
plt.tight_layout(); plt.savefig(f"{FIG}/06_oznitelik_onemi.png"); plt.close()

# Grafik 07: gerçek vs tahmin
pv = pred_te.select(LABEL, "prediction").sample(False, 0.01, seed=1).limit(5000).toPandas()
plt.figure(figsize=(6, 6))
plt.scatter(pv[LABEL], pv["prediction"], s=6, alpha=.2, color="#55A868")
lims = [0, max(pv[LABEL].max(), pv["prediction"].max())]
plt.plot(lims, lims, "r--", lw=1.5, label="Mükemmel tahmin")
plt.xlabel("Gerçek ücret ($)"); plt.ylabel("Tahmin ($)"); plt.title("Gerçek vs Tahmin (Test)")
plt.legend(); plt.tight_layout(); plt.savefig(f"{FIG}/07_gercek_vs_tahmin.png"); plt.close()

# Grafik 08: artıklar
pv["residual"] = pv[LABEL] - pv["prediction"]
plt.figure(figsize=(7, 4.2)); plt.hist(pv["residual"], bins=60, color="#8172B3", alpha=.8)
plt.axvline(0, color="red", ls="--"); plt.xlabel("Artık (gerçek − tahmin) $"); plt.ylabel("Frekans")
plt.title("Artıkların Dağılımı (≈0 = iyi)")
plt.tight_layout(); plt.savefig(f"{FIG}/08_artiklar.png"); plt.close()

# --- Regularization ---
banner("Regularization (L1 / L2 / ElasticNet)")
configs = [("OLS", 0.0, 0.0), ("Ridge (L2)", 0.3, 0.0), ("Lasso (L1)", 0.3, 1.0), ("ElasticNet", 0.3, 0.5)]
reg_table = []
for name, rp, en in configs:
    m = LinearRegression(featuresCol="features", labelCol=LABEL, solver="l-bfgs",
                         maxIter=100, regParam=rp, elasticNetParam=en).fit(train)
    met, _ = evaluate(m, name)
    met["regParam"] = rp; met["elasticNet"] = en
    met["nonzero_coefs"] = int(sum(1 for c in m.coefficients if abs(c) > 1e-6))
    reg_table.append(met)
save_results({"regularization": reg_table})
pd.DataFrame(reg_table).to_csv(f"{TAB}/regularization.csv", index=False)
plt.figure(figsize=(7.5, 4.3))
plt.bar([r["model"] for r in reg_table], [r["rmse_test"] for r in reg_table], color="#4C72B0")
for i, r in enumerate(reg_table):
    plt.text(i, r["rmse_test"], f"{r['rmse_test']:.2f}", ha="center", va="bottom")
plt.ylabel("Test RMSE ($)"); plt.title("Regularization Yöntemleri — Test Hatası")
plt.xticks(rotation=10); plt.tight_layout(); plt.savefig(f"{FIG}/09_regularization.png"); plt.close()

# --- Bias-Variance ---
banner("Bias-Variance (küçük örneklem + polinom + regParam taraması)")
small = data.sample(False, 0.0003, seed=7).limit(400)
poly = PolynomialExpansion(degree=5, inputCol="features", outputCol="poly")
small = poly.transform(small).select(F.col("poly").alias("features"), LABEL).cache()
s_train, s_test = small.randomSplit([0.6, 0.4], seed=7)
s_train.cache(); s_test.cache()
print(f"Demo eğitim: {s_train.count()}  test: {s_test.count()}  (bilerek KÜÇÜK)")
ev = RegressionEvaluator(labelCol=LABEL, metricName="rmse")
bv = []
for rp in [0.0, 0.001, 0.01, 0.05, 0.2, 1.0, 5.0, 20.0]:
    m = LinearRegression(featuresCol="features", labelCol=LABEL, solver="l-bfgs",
                         maxIter=100, regParam=rp, elasticNetParam=0.0).fit(s_train)
    tr = ev.evaluate(m.transform(s_train)); te = ev.evaluate(m.transform(s_test))
    bv.append({"regParam": rp, "rmse_train": round(tr, 3), "rmse_test": round(te, 3)})
    print(f"   regParam={rp:<6} train={tr:7.3f}  test={te:7.3f}")
best = min(bv, key=lambda b: b["rmse_test"])
save_results({"bias_variance": bv, "bias_variance_best_regParam": best["regParam"]})
pd.DataFrame(bv).to_csv(f"{TAB}/bias_variance.csv", index=False)
x = [str(b["regParam"]) for b in bv]
plt.figure(figsize=(8, 4.6))
plt.plot(x, [b["rmse_train"] for b in bv], "o-", color="#4C72B0", label="Eğitim hatası")
plt.plot(x, [b["rmse_test"] for b in bv], "s-", color="#C44E52", label="Test hatası")
plt.xlabel("Regularization gücü (regParam) →"); plt.ylabel("RMSE ($)")
plt.title("Bias-Variance Dengesi\n(sol=aşırı öğrenme/yüksek varyans, sağ=eksik öğrenme/yüksek bias)")
plt.legend(); plt.tight_layout(); plt.savefig(f"{FIG}/10_bias_variance.png"); plt.close()
print(f"En iyi denge: regParam={best['regParam']} (test RMSE={best['rmse_test']})")
print("Regresyon grafikleri kaydedildi (05-10).")
spark.stop()
