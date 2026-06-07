# -*- coding: utf-8 -*-
"""Spark Web UI (ARAYÜZ) demosu.
Çalıştır:  python3 src/spark_ui_demo.py
Sonra tarayıcıda http://localhost:4040 adresini aç → Jobs, Stages, DAG, SQL,
Executors sekmelerini hocaya canlı göster. Enter'a basınca Spark kapanır."""
import os, sys
os.environ["JAVA_HOME"] = "/opt/homebrew/opt/openjdk@17"
os.environ["PATH"] = os.environ["JAVA_HOME"] + "/bin:" + os.environ["PATH"]
os.environ["PYSPARK_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F
spark = (SparkSession.builder.appName("NYC-Taxi-WebUI-Demo")
         .master("local[*]").config("spark.driver.memory", "4g").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

print("\n" + "="*60)
print("  SPARK WEB UI:", spark.sparkContext.uiWebUrl)
print("  ^ Bu adresi tarayıcıda aç (genelde http://localhost:4040)")
print("="*60 + "\n")

# UI'da iş görünmesi için birkaç gerçek işlem çalıştıralım
df = spark.read.parquet("/Users/busratuter/big-data-project/data/yellow_tripdata_2023-01.parquet")
print("Satır sayısı:", df.count())
df.groupBy("payment_type").count().show()
df.createOrReplaceTempView("t")
spark.sql("SELECT hour(tpep_pickup_datetime) h, COUNT(*) c FROM t GROUP BY h ORDER BY c DESC").show(5)

input("\n>>> Web UI açık. İncelemeyi bitirince Enter'a bas (Spark kapanır)...")
spark.stop()
print("Spark kapatıldı.")
