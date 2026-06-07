# -*- coding: utf-8 -*-
"""Ortak yardımcılar — tüm analiz script'leri bunu import eder.
İçerik: Spark ortamı, SparkSession, veri yükleme+temizleme, sonuç kaydı.
Böylece temizleme/feature kodu TEK yerde durur (kod tekrarı yok)."""
import os, sys, json

# ---- Java / Spark ortamı (SparkSession'dan ÖNCE ayarlanmalı) ----
JAVA_HOME = "/opt/homebrew/opt/openjdk@17"
os.environ["JAVA_HOME"] = JAVA_HOME
os.environ["PATH"] = JAVA_HOME + "/bin:" + os.environ.get("PATH", "")
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F

BASE = "/Users/busratuter/big-data-project"
DATA = f"{BASE}/data/yellow_tripdata_2023-01.parquet"
ZONES = f"{BASE}/data/taxi_zone_lookup.csv"
FIG = f"{BASE}/output/figures"
TAB = f"{BASE}/output/tables"
RESULTS = f"{BASE}/output/results.json"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)


def get_spark(app):
    """Yerel modda (local[*]) bir SparkSession oluşturur."""
    spark = (SparkSession.builder.appName(app).master("local[*]")
             .config("spark.driver.memory", "4g")
             .config("spark.sql.shuffle.partitions", "8").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def banner(msg):
    print(f"\n{'='*70}\n{msg}\n{'='*70}", flush=True)


def load_and_clean(spark):
    """Parquet'i yükler → aykırı/eksik kayıtları temizler → öznitelik türetir.
    Dönen DataFrame cache'lenir. TÜM analizler aynı temiz veriyi kullanır."""
    df = spark.read.parquet(DATA)
    df = (df.withColumn("trip_duration_min",
            (F.col("tpep_dropoff_datetime").cast("timestamp").cast("long")
             - F.col("tpep_pickup_datetime").cast("timestamp").cast("long")) / 60.0)
            .withColumn("pickup_hour", F.hour("tpep_pickup_datetime"))
            .withColumn("dow", F.dayofweek("tpep_pickup_datetime"))
            .withColumn("is_weekend", F.when(F.col("dow").isin(1, 7), 1).otherwise(0)))
    df = df.withColumn("avg_speed_mph",
            F.when(F.col("trip_duration_min") > 0,
                   F.col("trip_distance") / (F.col("trip_duration_min") / 60.0)))
    df = df.filter(
        (F.col("fare_amount") >= 2.5) & (F.col("fare_amount") <= 300) &
        (F.col("trip_distance") >= 0.1) & (F.col("trip_distance") <= 100) &
        (F.col("trip_duration_min") >= 1) & (F.col("trip_duration_min") <= 180) &
        (F.col("passenger_count") >= 1) & (F.col("passenger_count") <= 6) &
        (F.col("avg_speed_mph") >= 1) & (F.col("avg_speed_mph") <= 80)
    ).dropna(subset=["fare_amount", "trip_distance", "trip_duration_min",
                     "passenger_count", "pickup_hour", "is_weekend"])
    return df.cache()


def load_results():
    """Mevcut results.json'ı oku (yoksa boş sözlük)."""
    return json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}


def save_results(updates):
    """results.json'ı OKU-BİRLEŞTİR-YAZ. Her script kendi anahtarlarını ekler;
    böylece tek bir results.json dosyasında tüm metrikler toplanır."""
    r = load_results()
    r.update(updates)
    json.dump(r, open(RESULTS, "w"), indent=2, ensure_ascii=False)
    return r
