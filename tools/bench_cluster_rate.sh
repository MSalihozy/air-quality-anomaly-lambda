#!/usr/bin/env bash
# One rate-controlled point: hold the offered load fixed, vary the worker
# count, and measure steady-state end-to-end latency and consumer lag.
#
# This complements tools/bench_cluster.sh. A drain test measures the maximum
# rate but says nothing about latency, because every record has been sitting
# in the topic since before the run began. Here the producer is throttled and
# runs alongside the consumer, so the latency column carries the real
# producer-to-scored interval.
#
# The offered rate comes from the drain results: 50,000 rec/s is above what
# one worker sustains (45,000) and below what two sustain (70,000), so one
# worker must fall behind and two must keep up.
#
# Usage: WORKERS=1 tools/bench_cluster_rate.sh
set -euo pipefail

WORKERS=${WORKERS:-1}
CORES=${CORES:-2}
WMEM=${WMEM:-2500m}
EXEC_MEM=${EXEC_MEM:-2g}
DRIVER_MEM=${DRIVER_MEM:-4g}
PARTITIONS=${PARTITIONS:-6}
TRIGGER=${TRIGGER:-10}
# Must exceed offered rate x trigger, or the cap itself is the bottleneck and
# no number of workers can keep up.
MAXOFF=${MAXOFF:-600000}
POLLS=${POLL_SECONDS:-1}
DRAINP=${DRAIN_POLLS:-5}
MAXRUN=${MAXRUN:-1800}
SENDERS=${SENDERS:-4}
MULT_PER=${MULT_PER:-19}
RATE_PER=${RATE_PER:-12500}
TOPIC=${KAFKA_TOPIC_AIR:-air_quality_events}

PYBIN=${PYBIN:-}
if [ -z "$PYBIN" ]; then
  for c in "$PWD/.venv/bin/python" "$(command -v python 2>/dev/null)" \
           "$(command -v python3 2>/dev/null)"; do
    if [ -n "$c" ] && "$c" -c "import pandas, kafka" >/dev/null 2>&1; then
      PYBIN="$c"; break
    fi
  done
fi
if [ -z "$PYBIN" ]; then echo "  no usable interpreter; set PYBIN" >&2; exit 1; fi
echo "  interpreter: $PYBIN"

RATE=$((SENDERS * RATE_PER))
MULT=$((SENDERS * MULT_PER))
TAG="rate${RATE}_w${WORKERS}_c${CORES}${TAG_SUFFIX:-}"
OUT=data/bench
mkdir -p "$OUT"
DONE="$OUT/${TAG}.done"

echo "===== $TAG : workers=$WORKERS cores=$((WORKERS*CORES)) offered=${RATE} rec/s trigger=${TRIGGER}s"

if ! (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -q ":9092 "; then
  echo "  Kafka is not listening on 9092. Start the broker first." >&2; exit 1
fi

"$KAFKA_HOME/bin/kafka-topics.sh" --bootstrap-server localhost:9092 \
  --delete --topic "$TOPIC" >/dev/null 2>&1 || true
sleep 3
"$KAFKA_HOME/bin/kafka-topics.sh" --bootstrap-server localhost:9092 --create \
  --topic "$TOPIC" --partitions "$PARTITIONS" --replication-factor 1 >/dev/null
echo "  topic recreated with $PARTITIONS partitions"

rm -rf "data/checkpoints/raw_events_${TAG}" \
       "data/checkpoints/aggregates_${TAG}" \
       "data/checkpoints/console_alerts_${TAG}" \
       "data/raw_parquet/events_${TAG}" \
       "data/raw_parquet/aggregates_${TAG}" \
       "$OUT/${TAG}.jsonl" "$DONE"

tools/cluster_up.sh "$WORKERS" "$CORES" "$WMEM"

START=$(date +%s)
RUN_TAG="$TAG" SPARK_MASTER="spark://127.0.0.1:7077" SHUFFLE_PARTITIONS="$PARTITIONS" \
TRIGGER_SECONDS="$TRIGGER" MAX_OFFSETS_PER_TRIGGER="$MAXOFF" CONSOLE_SINK=0 \
METRICS_PATH="$OUT/${TAG}.jsonl" POLL_SECONDS="$POLLS" DRAIN_POLLS="$DRAINP" \
MAX_RUNTIME_SECONDS="$MAXRUN" LOAD_DONE_FILE="$DONE" \
PYSPARK_PYTHON="$PYBIN" PYSPARK_DRIVER_PYTHON="$PYBIN" \
"$SPARK_HOME/bin/spark-submit" \
  --driver-memory "$DRIVER_MEM" \
  --executor-memory "$EXEC_MEM" \
  --executor-cores "$CORES" \
  --total-executor-cores $((WORKERS * CORES)) \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
  speed_layer/streaming_app.py > "$OUT/${TAG}.log" 2>&1 &
SPARK_PID=$!

# Nothing may be produced until the consumer is actually reading, or the first
# records would sit in the topic unread and their latency would be inflated.
echo -n "  waiting for Spark"
for i in $(seq 1 180); do
  if grep -q "rec/s" "$OUT/${TAG}.log" 2>/dev/null; then echo " ready (${i}s)"; break; fi
  if ! kill -0 "$SPARK_PID" 2>/dev/null; then
    echo " DIED"; tail -25 "$OUT/${TAG}.log"; tools/cluster_down.sh "$WORKERS"; exit 1
  fi
  echo -n "."; sleep 1
done

echo "  $SENDERS senders x $MULT_PER replicas at $RATE_PER rec/s = $RATE rec/s offered"
rm -f "$OUT/load_${TAG}_s"*.json
SPIDS=()
for k in $(seq 0 $((SENDERS - 1))); do
  "$PYBIN" -u -m tools.load_generator --multiplier "$MULT_PER" --rate "$RATE_PER" \
    --replica-offset $((k * MULT_PER)) \
    --out "$OUT/load_${TAG}_s${k}.json" > "$OUT/load_${TAG}_s${k}.log" 2>&1 &
  SPIDS+=($!)
done
for pid in "${SPIDS[@]}"; do wait "$pid"; done
"$PYBIN" - <<PY
import json, glob
fs = sorted(glob.glob("$OUT/load_${TAG}_s*.json"))
recs = sum(json.load(open(f))["records"] for f in fs)
sec  = max(json.load(open(f))["seconds"] for f in fs)
json.dump({"records": recs, "seconds": sec, "achieved_rate": recs / sec,
           "senders": len(fs)}, open("$OUT/load_${TAG}.json", "w"), indent=2)
print(f"  offered {recs:,} records in {sec:.1f}s = {recs/sec:,.0f} rec/s achieved")
PY
touch "$DONE"
echo "  load complete; Spark may now drain"

wait "$SPARK_PID" || true
END=$(date +%s)
tools/cluster_down.sh "$WORKERS"
rm -f "$DONE"
echo "  wall clock: $((END - START))s"
tail -4 "$OUT/${TAG}.log"
echo "  metrics: $OUT/${TAG}.jsonl"
