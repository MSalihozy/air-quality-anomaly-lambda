#!/usr/bin/env bash
# Bring up a Spark standalone cluster on this host: one master and N workers.
#
# Each worker is a separate JVM registered with the standalone cluster manager
# and runs its own executor JVM, so an application submitted here is scheduled
# across processes rather than across threads of a single process. That is the
# distinction this experiment needs: local[N] shares one JVM and therefore
# cannot show whether the design distributes.
#
# Usage: tools/cluster_up.sh <workers> [cores_per_worker] [mem_per_worker]
set -euo pipefail

WORKERS="${1:?usage: tools/cluster_up.sh <workers> [cores_per_worker] [mem_per_worker]}"
CORES="${2:-2}"
MEM="${3:-2500m}"
: "${SPARK_HOME:?SPARK_HOME is not set}"

MASTER_HOST=127.0.0.1
MASTER_PORT=7077
MASTER_URL="spark://${MASTER_HOST}:${MASTER_PORT}"

# A cluster left over from an earlier point would register its workers with
# this one and silently change the core count, so clear it first.
SPARK_WORKER_INSTANCES=8 "$SPARK_HOME/sbin/stop-worker.sh" >/dev/null 2>&1 || true
"$SPARK_HOME/sbin/stop-master.sh" >/dev/null 2>&1 || true
sleep 2

SPARK_MASTER_HOST="$MASTER_HOST" SPARK_MASTER_PORT="$MASTER_PORT" \
  "$SPARK_HOME/sbin/start-master.sh" >/dev/null

echo -n "  master"
for i in $(seq 1 60); do
  if (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -q ":${MASTER_PORT} "; then
    echo " up on ${MASTER_URL} (${i}s)"; break
  fi
  echo -n "."; sleep 1
done

SPARK_WORKER_INSTANCES="$WORKERS" \
SPARK_WORKER_CORES="$CORES" \
SPARK_WORKER_MEMORY="$MEM" \
  "$SPARK_HOME/sbin/start-worker.sh" "$MASTER_URL" >/dev/null

echo "  requested ${WORKERS} x ${CORES} cores x ${MEM} = $((WORKERS * CORES)) cores total"
sleep 6

# Verify against the master itself rather than trusting the start script.
python3 - <<'PY'
import json, urllib.request, sys
try:
    d = json.load(urllib.request.urlopen("http://localhost:8080/json/", timeout=10))
except Exception as exc:
    print(f"  could not read master status: {exc}")
    sys.exit(0)
alive = [w for w in d.get("workers", []) if w.get("state") == "ALIVE"]
print(f"  ALIVE workers: {len(alive)}"
      f"   cores: {sum(w['cores'] for w in alive)}"
      f"   memory: {sum(w['memory'] for w in alive)} MB")
PY
