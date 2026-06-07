# -*- coding: utf-8 -*-
"""
04 — DECISION TREE / RANDOM FOREST: YÜKSEK BAHŞİŞ TAHMİNİ
=========================================================
  - impurity='entropy'  -> sınavdaki entropi konusu
  - featureImportances  -> hangi öznitelik önemli
  - DT vs RF, confusion matrix
  - entropi karar ağacının çizimi (sklearn ile, dengeli sınıf)
Not: Bahşiş yalnızca KREDİ KARTI ödemelerinde kayıtlı (nakitte 0). Yanlılığı
önlemek için sadece kart ödemeleri kullanılır.
Çıktı: figür 14-17, results.json (tip_*, decision_tree, random_forest, ...).
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from common import get_spark, load_and_clean, save_results, banner, FIG, TAB

plt.rcParams.update({"figure.dpi": 120, "font.size": 11, "axes.grid": True})
spark = get_spark("04-DecisionTree")
df = load_and_clean(spark)

# --- Hedef: yüksek bahşiş (sadece kredi kartı) ---
banner("Hedef değişken: yüksek bahşiş (>=%20), sadece kredi kartı")
card = df.filter((F.col("payment_type") == 1) & (F.col("fare_amount") > 0))
card = card.withColumn("tip_pct", F.col("tip_amount") / F.col("fare_amount"))
card = card.filter((F.col("tip_pct") >= 0) & (F.col("tip_pct") <= 1.0))
THRESH = 0.20
card = card.withColumn("label", F.when(F.col("tip_pct") >= THRESH, 1.0).otherwise(0.0)).cache()
n_card = card.count(); rate = card.filter(F.col("label") == 1).count() / n_card
print(f"Kredi kartı yolculuğu: {n_card:,}  |  'Yüksek bahşiş' oranı: %{100*rate:.1f}")
save_results({"tip_n": n_card, "tip_threshold": THRESH, "tip_high_rate": round(rate, 3)})

CF = ["trip_distance", "trip_duration_min", "pickup_hour", "passenger_count",
      "is_weekend", "fare_amount", "avg_speed_mph"]
CF_TR = ["Mesafe", "Süre(dk)", "Saat", "Yolcu", "Haftasonu", "Ücret", "Hız"]
cdata = VectorAssembler(inputCols=CF, outputCol="features").transform(card).select("features", "label").cache()
ctrain, ctest = cdata.randomSplit([0.8, 0.2], seed=42)
ctrain.cache(); ctest.cache()

ev_auc = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
ev_acc = MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy")
ev_f1 = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
def eval_clf(model, name):
    p = model.transform(ctest)
    out = {"model": name, "accuracy": round(ev_acc.evaluate(p), 4),
           "auc": round(ev_auc.evaluate(p), 4), "f1": round(ev_f1.evaluate(p), 4)}
    print(f"  {name:<16} Accuracy={out['accuracy']:.4f}  AUC={out['auc']:.4f}  F1={out['f1']:.4f}")
    return out, p

# --- Decision Tree ---
banner("Decision Tree (impurity=entropy)")
m_dt = DecisionTreeClassifier(labelCol="label", featuresCol="features",
                              impurity="entropy", maxDepth=5, seed=42).fit(ctrain)
dt_m, _ = eval_clf(m_dt, "Decision Tree")
imp = sorted(zip(CF_TR, m_dt.featureImportances.toArray()), key=lambda x: x[1], reverse=True)
save_results({"decision_tree": dt_m, "dt_importances": {f: round(float(v), 4) for f, v in imp}})
plt.figure(figsize=(7, 4.2))
plt.barh([f for f, _ in imp][::-1], [v for _, v in imp][::-1], color="#55A868")
plt.xlabel("Önem (bilgi kazancına katkı)"); plt.title("Decision Tree — Bahşişi Etkileyen Öznitelikler")
plt.tight_layout(); plt.savefig(f"{FIG}/14_dt_onem.png"); plt.close()

# --- Random Forest ---
banner("Random Forest (50 ağaç)")
m_rf = RandomForestClassifier(labelCol="label", featuresCol="features", impurity="entropy",
                              numTrees=50, maxDepth=8, seed=42).fit(ctrain)
rf_m, rf_pred = eval_clf(m_rf, "Random Forest")
imp2 = sorted(zip(CF_TR, m_rf.featureImportances.toArray()), key=lambda x: x[1], reverse=True)
save_results({"random_forest": rf_m, "rf_importances": {f: round(float(v), 4) for f, v in imp2}})

# DT vs RF + confusion matrix
plt.figure(figsize=(6.5, 4.3))
mods = ["Decision Tree", "Random Forest"]; accs = [dt_m["accuracy"], rf_m["accuracy"]]
aucs = [dt_m["auc"], rf_m["auc"]]; x = range(len(mods)); w = 0.35
plt.bar([i - w/2 for i in x], accs, w, label="Accuracy", color="#4C72B0")
plt.bar([i + w/2 for i in x], aucs, w, label="AUC", color="#C44E52")
plt.xticks(list(x), mods); plt.ylim(0, 1); plt.legend()
for i, (a, u) in enumerate(zip(accs, aucs)):
    plt.text(i - w/2, a, f"{a:.3f}", ha="center", va="bottom", fontsize=9)
    plt.text(i + w/2, u, f"{u:.3f}", ha="center", va="bottom", fontsize=9)
plt.title("Decision Tree vs Random Forest")
plt.tight_layout(); plt.savefig(f"{FIG}/15_dt_vs_rf.png"); plt.close()

cm = rf_pred.groupBy("label", "prediction").count().toPandas()
M = [[0, 0], [0, 0]]
for r in cm.itertuples():
    M[int(r.label)][int(r.prediction)] = r.count
plt.figure(figsize=(5, 4.3)); plt.imshow(M, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, f"{M[i][j]:,}".replace(",", "."), ha="center", va="center",
                 color="white" if M[i][j] > max(max(M))/2 else "black", fontsize=13)
plt.xticks([0, 1], ["Tahmin: Düşük", "Tahmin: Yüksek"])
plt.yticks([0, 1], ["Gerçek: Düşük", "Gerçek: Yüksek"])
plt.title("Confusion Matrix (Random Forest)")
plt.tight_layout(); plt.savefig(f"{FIG}/16_confusion.png"); plt.close()
print("Sınıflandırma grafikleri kaydedildi (14-16).")

# --- Karar ağacı çizimi (entropi, dengeli sınıf, sklearn) ---
banner("Karar ağacı çizimi (maxDepth=3, entropy, balanced)")
from sklearn.tree import DecisionTreeClassifier as SkDT, plot_tree, export_text
pdf = card.select(*CF, "label").sample(False, 0.1, seed=42).limit(200000).toPandas()
sk = SkDT(criterion="entropy", max_depth=3, class_weight="balanced",
          random_state=42).fit(pdf[CF], pdf["label"])
plt.figure(figsize=(22, 11))
plot_tree(sk, feature_names=CF_TR, class_names=["Düşük bahşiş", "Yüksek bahşiş"],
          filled=True, rounded=True, fontsize=11, impurity=True, proportion=True)
plt.title("Karar Ağacı — Yüksek Bahşiş Tahmini (entropy ile bölünme, maxDepth=3)\n"
          "Her düğümde: koşul · entropy · örnek oranı · sınıf dağılımı", fontsize=15)
plt.tight_layout(); plt.savefig(f"{FIG}/17_karar_agaci.png", dpi=120); plt.close()
open(f"{TAB}/karar_agaci_kurallar.txt", "w").write(export_text(sk, feature_names=CF_TR))
print("Karar ağacı çizildi (17).")
spark.stop()
