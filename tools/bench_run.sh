#!/usr/bin/env bash
# One benchmark point, start to finish.
#
# Each point needs a clean slate: a checkpoint remembers which offsets it has
# consumed, so re-running a tag without clearing it reads nothing, and stale
# records left in the topic would be timestamped before the run and ruin the
# latency measurement.
#
# The sentinel file is what bounds the run. A throttled producer keeps Spark
# permanently caught up, so zero backlog says nothing about whether the load
# has finished; without the sentinel Spark stops while the producer is still
# sending and most of the load is never read.
set -euo pipefail

PARTITIONS=${PARTITIONS:-4}
CORES=${CORES:-4}
MULT=${MULT:-1}
TRIGGER=${TRIGGER:-30}
MAXRUN=${MAXRUN:-900}
RATE=${RATE:-0}
# Parallel senders. One Python producer tops out near 17k rec/s on this host,
# so higher offered rates need several. Each sender owns a disjoint block of
# replica indices: overlapping blocks would emit identical event_ids and the
# deduplicator would discard all but one copy, silently capping the load.
SENDERS=${SENDERS:-1}
MULT_PER=${MULT_PER:-72}
RATE_PER=${RATE_PER:-8000}
TOPIC=${KAFKA_TOPIC_AIR:-air_quality_events}
if [ "$SENDERS" -gt 1 ]; then
  MULT=$((SENDERS * MULT_PER))
  RATE=$((SENDERS * RATE_PER))
  TAG="p${PARTITIONS}_c${CORES}_m${MULT}_t${TRIGGER}_s${SENDERS}"
else
  TAG="p${PARTITIONS}_c${CORES}_m${MULT}_t${TRIGGER}"
fi
OUT=data/bench
mkdir -p "$OUT"
DONE="$OUT/${TAG}.done"

echo "===== $TAG : partitions=$PARTITIONS cores=$CORES mult=$MULT trigger=${TRIGGER}s rate=${RATE}"

# 1) Fresh topic
"$KAFKA_HOME/bin/kafka-topics.sh" --bootstrap-server localhost:9092 \
  --delete --topic "$TOPIC" >/dev/null 2>&1 || true
sleep 3
"$KAFKA_HOME/bin/kafka-topics.sh" --bootstrap-server localhost:9092 --create \
  --topic "$TOPIC" --partitions "$PARTITIONS" --replication-factor 1 >/dev/null
echo "  topic recreated with $PARTITIONS partitions"

# 2) Fresh state for this tag
rm -rf "data/checkpoints/raw_events_${TAG}" \
       "data/checkpoints/aggregates_${TAG}" \
       "data/checkpoints/console_alerts_${TAG}" \
       "data/raw_parquet/events_${TAG}" \
       "data/raw_parquet/aggregates_${TAG}" \
       "$OUT/${TAG}.jsonl" "$DONE"

# 3) Spark in the background, gated on the sentinel
RUN_TAG="$TAG" SPARK_MASTER="local[${CORES}]" SHUFFLE_PARTITIONS="$PARTITIONS" \
TRIGGER_SECONDS="$TRIGGER" CONSOLE_SINK=0 METRICS_PATH="$OUT/${TAG}.jsonl" \
POLL_SECONDS=5 DRAIN_POLLS=3 MAX_RUNTIME_SECONDS="$MAXRUN" LOAD_DONE_FILE="$DONE" \
"$SPARK_HOME/bin/spark-submit" \
  --driver-memory "${DRIVER_MEM:-6g}" \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
  speed_layer/streaming_app.py > "$OUT/${TAG}.log" 2>&1 &
SPARK_PID=$!

# 4) Wait until it is actually consuming before producing anything
echo -n "  waiting for Spark"
for i in $(seq 1 120); do
  if grep -q "rec/s" "$OUT/${TAG}.log" 2>/dev/null; then echo " ready (${i}s)"; break; fi
  if ! kill -0 "$SPARK_PID" 2>/dev/null; then
    echo " DIED"; tail -25 "$OUT/${TAG}.log"; exit 1
  fi
  echo -n "."; sleep 1
done

# 5) Load, then signal that the offered load is complete
if [ "$SENDERS" -le 1 ]; then
  python -u -m tools.load_generator --multiplier "$MULT" --rate "$RATE" \
    --out "$OUT/load_${TAG}.json" 2>&1 | tee "$OUT/load_${TAG}.log" | tail -2
else
  echo "  $SENDERS senders x $MULT_PER replicas at $RATE_PER rec/s = $RATE rec/s offered"
  rm -f "$OUT/load_${TAG}_s"*.json
  SPIDS=()
  for k in $(seq 0 $((SENDERS - 1))); do
    python -u -m tools.load_generator --multiplier "$MULT_PER" --rate "$RATE_PER" \
      --replica-offset $((k * MULT_PER)) \
      --out "$OUT/load_${TAG}_s${k}.json" > "$OUT/load_${TAG}_s${k}.log" 2>&1 &
    SPIDS+=($!)
  done
  # Wait only for the senders. A bare `wait` also waits for the Spark process,
  # which cannot finish until the sentinel below exists, so the run would idle
  # until its own timeout instead of draining.
  for pid in "${SPIDS[@]}"; do wait "$pid"; done
  python - <<PY
import json, glob
fs = sorted(glob.glob("$OUT/load_${TAG}_s*.json"))
recs = sum(json.load(open(f))["records"] for f in fs)
sec = max(json.load(open(f))["seconds"] for f in fs)
json.dump({"records": recs, "seconds": sec, "achieved_rate": recs / sec,
           "senders": len(fs)}, open("$OUT/load_${TAG}.json", "w"), indent=2)
print(f"  {len(fs)} senders: {recs:,} records in {sec:.1f}s = {recs/sec:,.0f} rec/s")
PY
fi
touch "$DONE"
echo "  load complete; Spark may now drain"

# 6) Let Spark finish the backlog and stop on its own
wait "$SPARK_PID" || true
rm -f "$DONE"
tail -4 "$OUT/${TAG}.log"
echo "  done: $OUT/${TAG}.jsonl"
