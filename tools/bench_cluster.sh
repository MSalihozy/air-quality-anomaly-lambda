#!/usr/bin/env bash
# One horizontal-scaling point: how fast does a W-worker standalone cluster
# drain a pre-filled topic?
#
# Why the topic is filled before Spark starts, unlike tools/bench_run.sh: on
# this host one Python sender tops out near 17k rec/s and four near 54k, while
# the pipeline absorbed 48k rec/s with no backlog. The producer, not Spark, was
# the bottleneck in the earlier sweep, which is why throughput appeared to
# saturate at four cores. Filling the topic first removes the producer from the
# measurement: what is timed is how fast the cluster clears a backlog it starts
# behind on, which is the pipeline's own maximum rate. The app reads
# startingOffsets=earliest, so records written before it starts are consumed.
#
# Usage: WORKERS=1 tools/bench_cluster.sh
set -euo pipefail

WORKERS=${WORKERS:-1}
CORES=${CORES:-2}
WMEM=${WMEM:-2500m}
EXEC_MEM=${EXEC_MEM:-2g}
DRIVER_MEM=${DRIVER_MEM:-4g}
PARTITIONS=${PARTITIONS:-6}
# A 1-second trigger with a bounded batch makes triggers fire back to back: the
# next batch is already overdue when the previous ends, so the run goes flat
# out. An unbounded batch would pull all 1.45M records into one state update
# and risk the heap; 200k bounds each batch's state.
TRIGGER=${TRIGGER:-1}
MAXOFF=${MAXOFF:-200000}
# The drain time is read off the polling loop, so the poll interval sets
# the resolution of the headline number: at 5 s a 24 s drain carries 20
# per cent quantisation error. 1 s polling costs nothing.
POLLS=${POLL_SECONDS:-5}
DRAINP=${DRAIN_POLLS:-3}
MAXRUN=${MAXRUN:-2400}
SENDERS=${SENDERS:-4}
MULT_PER=${MULT_PER:-18}
TOPIC=${KAFKA_TOPIC_AIR:-air_quality_events}
# Driver and executors must run the same interpreter: with local[*] they were
# one process and this never mattered, but the executors are separate JVMs now.
# `python` exists only inside the virtualenv on this host and the system
# python3 carries none of the project's packages, so pick an interpreter that
# actually imports what the load generator and the app need.
PYBIN=${PYBIN:-}
if [ -z "$PYBIN" ]; then
  for c in "$PWD/.venv/bin/python" "$(command -v python 2>/dev/null)" \
           "$(command -v python3 2>/dev/null)"; do
    if [ -n "$c" ] && "$c" -c "import pandas, kafka" >/dev/null 2>&1; then
      PYBIN="$c"; break
    fi
  done
fi
if [ -z "$PYBIN" ]; then
  echo "  no interpreter with pandas and kafka found; set PYBIN" >&2
  exit 1
fi
echo "  interpreter: $PYBIN"

MULT=$((SENDERS * MULT_PER))
# A run that varies anything beyond the worker count needs its own tag, or it
# overwrites the point it is meant to be compared against.
TAG="w${WORKERS}_c${CORES}_m${MULT}${TAG_SUFFIX:-}"
OUT=data/bench
mkdir -p "$OUT"
DONE="$OUT/${TAG}.done"

echo "===== $TAG : workers=$WORKERS cores/worker=$CORES total=$((WORKERS*CORES)) partitions=$PARTITIONS"

# Fail fast if the broker is down: otherwise the topic command retries for a
# full minute and buries the real cause in connection warnings.
if ! (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -q ":9092 "; then
  echo "  Kafka is not listening on 9092. Start the broker first." >&2
  exit 1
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

echo "  filling topic: $SENDERS senders x $MULT_PER replicas"
rm -f "$OUT/load_${TAG}_s"*.json
SPIDS=()
for k in $(seq 0 $((SENDERS - 1))); do
  "$PYBIN" -u -m tools.load_generator --multiplier "$MULT_PER" --rate 0 \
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
print(f"  offered {recs:,} records in {sec:.1f}s")
PY

if [ -x "$KAFKA_HOME/bin/kafka-get-offsets.sh" ]; then
  INTOPIC=$("$KAFKA_HOME/bin/kafka-get-offsets.sh" --bootstrap-server localhost:9092 \
    --topic "$TOPIC" --time -1 | awk -F: '{s += $3} END {print s+0}')
else
  INTOPIC=$("$KAFKA_HOME/bin/kafka-run-class.sh" org.apache.kafka.tools.GetOffsetShell \
    --bootstrap-server localhost:9092 --topic "$TOPIC" --time -1 \
    | awk -F: '{s += $3} END {print s+0}')
fi
echo "  topic holds $INTOPIC records"

tools/cluster_up.sh "$WORKERS" "$CORES" "$WMEM"
touch "$DONE"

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
  speed_layer/streaming_app.py > "$OUT/${TAG}.log" 2>&1 || true
END=$(date +%s)

tools/cluster_down.sh "$WORKERS"
rm -f "$DONE"

echo "  wall clock: $((END - START))s   topic held: $INTOPIC records"
tail -4 "$OUT/${TAG}.log"
echo "  metrics: $OUT/${TAG}.jsonl"
