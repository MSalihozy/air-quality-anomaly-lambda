"""
Speed Layer — Spark Structured Streaming (TAM VERSİYON).

Yapılanlar:
  1. Kafka'dan air_quality_events topic'ini stream olarak oku
  2. JSON parse + şema uygulama
  3. Watermark (10 dk) + dedup (event_id üzerinden)
  4. Tumbling window (5 dk) ile istasyon × parametre ortalamaları
  5. Kuralcı anomali flag (PM2.5 > 150, CO > 25, NO2 > 200, ...)
  6. 3 paralel sink:
       - console (sadece anomali alarmları, debug için)
       - parquet/raw      (batch layer kaynağı)
       - parquet/aggregates (5dk pencere ortalamaları)

Her kayıt kendi uçtan uca gecikmesini de taşır: processed_at eksi ingested_at.
Bu, gecikme persentillerini sonradan parquet'ten hesaplanabilir kılar.

Çalıştırma:
  spark-submit \
      --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
      speed_layer/streaming_app.py

Ölçeklenebilirlik çalışmasında aşağıdaki değişkenler devreye girer. Hiçbiri
verilmezse davranış yukarıdaki üretim yapılandırmasıyla birebir aynıdır, yani
ölçülen boru hattı dağıtılan boru hattıdır:

  SPARK_MASTER            yürütücü çekirdek sayısı, örn. local[4]   (varsayılan local[*])
  SHUFFLE_PARTITIONS      shuffle partition sayısı                  (varsayılan 4)
  TRIGGER_SECONDS         micro-batch aralığı                       (varsayılan 30)
  MAX_OFFSETS_PER_TRIGGER batch başına üst sınır                    (varsayılan sınırsız)
  RUN_TAG                 çıktı/checkpoint dizinlerini ayırır       (varsayılan yok)
  CONSOLE_SINK            0 ile konsol sink'i kapatılır             (varsayılan 1)
  METRICS_PATH            her yoklamada JSONL metrik satırı yazar   (varsayılan yok)
  POLL_SECONDS            yoklama aralığı                           (varsayılan 5)
  DRAIN_POLLS             üst üste kaç boş yoklamada durulacağı     (varsayılan 3)
  MAX_RUNTIME_SECONDS     üst süre sınırı, 0 sınırsız               (varsayılan 0)
"""
import json
import os
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, to_timestamp, window, avg, count,
    when, lit, expr, current_timestamp,
)
from pyspark.sql.types import (
    StructType, StructField, StringType, DoubleType, TimestampType,
)

# --- Yapılandırma ---
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC = os.getenv("KAFKA_TOPIC_AIR", "air_quality_events")

SPARK_MASTER = os.getenv("SPARK_MASTER", "local[*]")
SHUFFLE_PARTITIONS = os.getenv("SHUFFLE_PARTITIONS", "4")
TRIGGER_SECONDS = int(os.getenv("TRIGGER_SECONDS", "30"))
MAX_OFFSETS_PER_TRIGGER = os.getenv("MAX_OFFSETS_PER_TRIGGER", "").strip()
RUN_TAG = os.getenv("RUN_TAG", "").strip()
CONSOLE_SINK = os.getenv("CONSOLE_SINK", "1") == "1"
METRICS_PATH = os.getenv("METRICS_PATH", "").strip()
POLL_SECONDS = float(os.getenv("POLL_SECONDS", "5"))
DRAIN_POLLS = int(os.getenv("DRAIN_POLLS", "3"))
MAX_RUNTIME_SECONDS = float(os.getenv("MAX_RUNTIME_SECONDS", "0"))
LOAD_DONE_FILE = os.getenv("LOAD_DONE_FILE", "").strip()

_sfx = f"_{RUN_TAG}" if RUN_TAG else ""
# Resolved against the project root rather than the process working directory:
# in standalone cluster mode the executors that write these paths run in their
# own work directory under SPARK_HOME, so a relative path silently sends the
# output there instead of into the project. Launched from the project root, as
# every reported run is, this resolves to exactly the same location as before.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_PROJECT_ROOT, "data", "raw_parquet")
RAW_PATH = f"{DATA_DIR}/events{_sfx}"
AGG_PATH = f"{DATA_DIR}/aggregates{_sfx}"
_CKPT_DIR = os.path.join(_PROJECT_ROOT, "data", "checkpoints")
CKPT_RAW = f"{_CKPT_DIR}/raw_events{_sfx}"
CKPT_AGG = f"{_CKPT_DIR}/aggregates{_sfx}"
CKPT_CONSOLE = f"{_CKPT_DIR}/console_alerts{_sfx}"

# Kuralcı anomali eşikleri (AQICN'in iaqi cinsinden — birim parametreye göre değişir,
# genel pratik: sağlıksız AQI band'leri civarı)
RULE_THRESHOLDS = {
    "pm25": 150.0,
    "pm10": 200.0,
    "co":   25.0,
    "no2":  200.0,
    "so2":  150.0,
    "o3":   150.0,
}

# --- Şema ---
event_schema = StructType([
    StructField("source",        StringType(), True),
    StructField("city",          StringType(), True),
    StructField("station_id",    StringType(), True),
    StructField("station_name",  StringType(), True),
    StructField("lat",           DoubleType(), True),
    StructField("lon",           DoubleType(), True),
    StructField("measured_at",   StringType(), True),  # ISO string, parse edilecek
    StructField("ingested_at",   StringType(), True),
    StructField("aqi",           DoubleType(), True),
    StructField("parameter",     StringType(), True),
    StructField("value",         DoubleType(), True),
    StructField("event_id",      StringType(), True),
])


def build_spark():
    return (
        SparkSession.builder
        .appName("AirQualitySpeedLayer")
        .master(SPARK_MASTER)
        .config("spark.sql.shuffle.partitions", SHUFFLE_PARTITIONS)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def _num(v):
    """Kafka metrikleri string olarak gelir; sayıya çevrilemeyeni None yap."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def snapshot_progress(queries):
    """Her sorgunun son micro-batch ilerlemesini tek satırlık sözlüklere indir."""
    rows = []
    for q in queries:
        p = q.lastProgress
        if not p:
            continue
        src = (p.get("sources") or [{}])[0] or {}
        met = src.get("metrics") or {}
        st = (p.get("stateOperators") or [{}])[0] or {}
        dur = p.get("durationMs") or {}
        rows.append({
            "wall_clock": time.time(),
            "query": p.get("name") or "unnamed",
            "batch_id": p.get("batchId"),
            "batch_timestamp": p.get("timestamp"),
            "num_input_rows": p.get("numInputRows"),
            "input_rows_per_second": p.get("inputRowsPerSecond"),
            "processed_rows_per_second": p.get("processedRowsPerSecond"),
            "trigger_execution_ms": dur.get("triggerExecution"),
            "add_batch_ms": dur.get("addBatch"),
            "offsets_behind_latest_max": _num(met.get("maxOffsetsBehindLatest")),
            "offsets_behind_latest_avg": _num(met.get("avgOffsetsBehindLatest")),
            "state_rows_total": st.get("numRowsTotal"),
            "state_memory_bytes": st.get("memoryUsedBytes"),
        })
    return rows


def run_metrics_loop(spark, queries):
    """Metrikleri yokla, boşaldığında veya süre dolduğunda sorguları durdur."""
    print(f"metrics -> {METRICS_PATH} (poll {POLL_SECONDS}s, "
          f"drain {DRAIN_POLLS}, max {MAX_RUNTIME_SECONDS or 'unlimited'}s)\n",
          flush=True)
    t0 = time.time()
    idle = 0
    seen = 0
    with open(METRICS_PATH, "a", buffering=1) as fh:
        header = {"event": "run_start", "wall_clock": t0,
                  "spark_master": SPARK_MASTER, "shuffle_partitions": SHUFFLE_PARTITIONS,
                  "trigger_seconds": TRIGGER_SECONDS,
                  "max_offsets_per_trigger": MAX_OFFSETS_PER_TRIGGER or None,
                  "run_tag": RUN_TAG or None, "topic": TOPIC,
                  "console_sink": CONSOLE_SINK, "raw_path": RAW_PATH}
        fh.write(json.dumps(header) + "\n")
        try:
            while True:
                time.sleep(POLL_SECONDS)
                rows = snapshot_progress(queries)
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
                if rows:
                    tot = sum(r["num_input_rows"] or 0 for r in rows)
                    lags = [r["offsets_behind_latest_max"] for r in rows
                            if r["offsets_behind_latest_max"] is not None]
                    lag = max(lags) if lags else None
                    rate = max((r["processed_rows_per_second"] or 0) for r in rows)
                    el = time.time() - t0
                    print(f"  {el:7.1f}s  in {tot:>9,}  "
                          f"{rate:>10,.0f} rec/s  "
                          f"lag {'n/a' if lag is None else format(lag, ',')}", flush=True)
                    # Boşalma ölçütü lag'dir: lastProgress son tamamlanan batch'i
                    # gösterir, yeni veri yoksa num_input_rows eski değerde takılı
                    # kalır ve satır sayısına bakmak koşuyu hiç bitirmez.
                    # Sıfır lag işin bittiğini değil, Spark'ın geride olmadığını
                    # gösterir. Kısıtlı hızda yük basan bir üreticiye Spark rahatça
                    # yetişir ve lag sürekli sıfır kalır, bu yüzden boşalma kuralı
                    # yalnızca üretici bittiğini bildirdikten sonra uygulanabilir.
                    seen += tot
                    load_done = (not LOAD_DONE_FILE) or os.path.exists(LOAD_DONE_FILE)
                    drained = load_done and seen > 0 and (
                        (lag == 0) if lag is not None else (tot == 0))
                    idle = idle + 1 if drained else 0
                    if idle >= DRAIN_POLLS:
                        print("\nbacklog drained; stopping")
                        break
                if MAX_RUNTIME_SECONDS and (time.time() - t0) >= MAX_RUNTIME_SECONDS:
                    print("\nmax runtime reached; stopping")
                    break
                for q in queries:
                    if not q.isActive:
                        print(f"\nquery '{q.name}' is no longer active; stopping")
                        return
        except KeyboardInterrupt:
            print("\ninterrupted; stopping")
        finally:
            # Bir sorguyu batch'in ortasinda durdurmak o batch'in yazma isini
            # iptal eder; tuttugu kayitlar sink'e hic ulasmaz ve kosu eksik
            # rapor eder. processAllAvailable() kaynakta bekleyen her seyi once
            # commit eder. Teklif edilen yuk bittigi icin burada bloke olmaz.
            for q in queries:
                try:
                    if q.isActive:
                        q.processAllAvailable()
                except Exception as exc:
                    print(f"  processAllAvailable('{q.name}') failed: {exc}")
            fh.write(json.dumps({"event": "run_end", "wall_clock": time.time(),
                                 "seconds": time.time() - t0}) + "\n")
            for q in queries:
                try:
                    q.stop()
                except Exception:
                    pass


def main():
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")
    print(f"Spark: {spark.version} | Kafka: {KAFKA_BOOTSTRAP} | Topic: {TOPIC}")
    print(f"master={SPARK_MASTER} shuffle={SHUFFLE_PARTITIONS} "
          f"trigger={TRIGGER_SECONDS}s "
          f"maxOffsetsPerTrigger={MAX_OFFSETS_PER_TRIGGER or 'unlimited'}")

    # 1) Kafka'dan oku
    reader = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", TOPIC)
        .option("startingOffsets", "earliest")
        .option("failOnDataLoss", "false")
    )
    if MAX_OFFSETS_PER_TRIGGER:
        reader = reader.option("maxOffsetsPerTrigger", MAX_OFFSETS_PER_TRIGGER)
    raw_df = reader.load()

    # 2) JSON parse + tipli kolonlar
    parsed_df = (
        raw_df
        .select(
            col("key").cast("string").alias("kafka_key"),
            from_json(col("value").cast("string"), event_schema).alias("ev"),
            col("timestamp").alias("kafka_ts"),
        )
        .select("kafka_key", "kafka_ts", "ev.*")
        # measured_at string ISO formatında geliyor — Timestamp'a çevir
        .withColumn("event_time", to_timestamp(col("measured_at")))
        .withColumn("ingested_time", to_timestamp(col("ingested_at")))
    )

    # 3) Watermark + dedup
    # event_id ile dedup, watermark 10 dakikalık geç gelme toleransı
    deduped_df = (
        parsed_df
        .withWatermark("event_time", "10 minutes")
        .dropDuplicates(["event_id"])
    )

    # 4) Anomali bayrağı (kuralcı, ileride IF UDF ile değiştirilecek)
    threshold_expr = " ".join([
        f"WHEN parameter = '{p}' AND value > {t} THEN true"
        for p, t in RULE_THRESHOLDS.items()
    ])
    flagged_df = deduped_df.withColumn(
        "is_outlier",
        expr(f"CASE {threshold_expr} ELSE false END")
    )

    # 4b) Uçtan uca gecikme: batch'in işlenme anı eksi üreticinin gönderme anı.
    # current_timestamp() batch içinde bir kez değerlendirilir, yani bu değer
    # kaydın ait olduğu micro-batch'in işlenme zamanıdır.
    timed_df = (
        flagged_df
        .withColumn("processed_at", current_timestamp())
        .withColumn(
            "latency_ms",
            (col("processed_at").cast("double") - col("ingested_time").cast("double")) * 1000.0,
        )
    )

    # 5a) RAW SINK — tüm dedup'lı event'ler Parquet'e (batch layer kaynağı)
    raw_query = (
        timed_df.writeStream
        .format("parquet")
        .option("path", RAW_PATH)
        .option("checkpointLocation", CKPT_RAW)
        .partitionBy("city", "parameter")
        .outputMode("append")
        .trigger(processingTime=f"{TRIGGER_SECONDS} seconds")
        .queryName("raw_events_sink")
        .start()
    )

    # 5b) WINDOWED AGGREGATES — 5 dakikalık tumbling window, istasyon × parametre ortalaması
    agg_df = (
        deduped_df
        .groupBy(
            window(col("event_time"), "5 minutes"),
            col("city"),
            col("station_id"),
            col("station_name"),
            col("parameter"),
        )
        .agg(
            avg("value").alias("value_avg"),
            count("*").alias("event_count"),
        )
        .select(
            col("window.start").alias("window_start"),
            col("window.end").alias("window_end"),
            "city", "station_id", "station_name", "parameter",
            "value_avg", "event_count",
        )
    )

    agg_query = (
        agg_df.writeStream
        .format("parquet")
        .option("path", AGG_PATH)
        .option("checkpointLocation", CKPT_AGG)
        .partitionBy("city", "parameter")
        .outputMode("append")
        .trigger(processingTime=f"{TRIGGER_SECONDS} seconds")
        .queryName("aggregates_sink")
        .start()
    )

    queries = [raw_query, agg_query]

    # 5c) CONSOLE SINK — sadece anomali alarmları
    if CONSOLE_SINK:
        alerts_df = (
            flagged_df
            .filter(col("is_outlier") == True)
            .select(
                "event_time", "city", "station_name", "parameter", "value",
                "aqi", "is_outlier",
            )
        )
        alerts_query = (
            alerts_df.writeStream
            .format("console")
            .option("truncate", "false")
            .option("numRows", 20)
            .option("checkpointLocation", CKPT_CONSOLE)
            .outputMode("append")
            .trigger(processingTime=f"{TRIGGER_SECONDS} seconds")
            .queryName("alerts_console")
            .start()
        )
        queries.append(alerts_query)

    print(f"\n=== {len(queries)} streaming query başladı ===")
    print(f"  Raw events  → {RAW_PATH}")
    print(f"  Aggregates  → {AGG_PATH}")
    if CONSOLE_SINK:
        print("  Alerts      → console (sadece is_outlier=true)")
    print()

    if METRICS_PATH:
        run_metrics_loop(spark, queries)
    else:
        print("Ctrl+C ile durdur.\n")
        spark.streams.awaitAnyTermination()


if __name__ == "__main__":
    main()
