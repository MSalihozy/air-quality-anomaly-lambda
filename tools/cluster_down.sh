#!/usr/bin/env bash
# Stop the standalone cluster started by tools/cluster_up.sh.
set -euo pipefail
: "${SPARK_HOME:?SPARK_HOME is not set}"
SPARK_WORKER_INSTANCES="${1:-8}" "$SPARK_HOME/sbin/stop-worker.sh" >/dev/null 2>&1 || true
"$SPARK_HOME/sbin/stop-master.sh" >/dev/null 2>&1 || true
echo "  cluster stopped"
