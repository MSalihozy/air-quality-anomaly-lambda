#!/usr/bin/env bash
# Start the KRaft broker if it is not already listening, then wait for it.
set -euo pipefail
: "${KAFKA_HOME:?KAFKA_HOME is not set}"

if (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -q ":9092 "; then
  echo "  broker already up"
  exit 0
fi

CFG=""
for c in "$KAFKA_HOME/config/kraft/server.properties" \
         "$KAFKA_HOME/config/kraft/reconfig-server.properties" \
         "$KAFKA_HOME/config/server.properties"; do
  if [ -f "$c" ]; then CFG="$c"; break; fi
done
if [ -z "$CFG" ]; then
  echo "  no KRaft config under $KAFKA_HOME/config" >&2
  exit 1
fi

"$KAFKA_HOME/bin/kafka-server-start.sh" -daemon "$CFG"
echo -n "  broker"
for i in $(seq 1 90); do
  if (ss -ltn 2>/dev/null || netstat -ltn 2>/dev/null) | grep -q ":9092 "; then
    echo " up (${i}s)"
    exit 0
  fi
  echo -n "."
  sleep 1
done
echo " did not come up" >&2
exit 1
