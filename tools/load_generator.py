"""Replay the frozen snapshot into Kafka at a controlled multiple of its volume.

Two properties of the pipeline force the design of this harness:

  * The speed layer deduplicates on event_id, which is deterministic. Sending
    the snapshot twice unchanged would therefore collapse to one copy and the
    measurement would record the deduplicator's reject rate, not throughput.
    Each replica appends a replica index to event_id.
  * The watermark advances on measured_at. Replaying historical timestamps
    would push the watermark to the snapshot's last measurement on the first
    batch and every later record would be discarded as late. Timestamps are
    therefore rebased onto the run's wall clock, which is also what makes the
    windowed aggregation behave as it does in live operation.

--no-send performs serialisation without producing, which establishes the
harness's own ceiling. Without that number a generator-bound run is
indistinguishable from a pipeline-bound one.
"""
import argparse, json, os, sys, time
from datetime import datetime, timezone

import pandas as pd

SCHEMA_FIELDS = ["source", "city", "station_id", "station_name", "lat", "lon",
                 "measured_at", "ingested_at", "aqi", "parameter", "value", "event_id"]
EID, MAT, IAT = "__EID__", "__MAT__", "__IAT__"


def build_templates(path):
    """Pre-serialise every record once, leaving the per-send fields as sentinels."""
    df = pd.read_parquet(path)
    missing = [c for c in SCHEMA_FIELDS if c not in df.columns]
    if missing:
        sys.exit(f"events parquet is missing {missing}")
    out = []
    for rec in df[SCHEMA_FIELDS].to_dict("records"):
        base_id, city = str(rec["event_id"]), str(rec["city"])
        rec["event_id"], rec["measured_at"], rec["ingested_at"] = EID, MAT, IAT
        for k in ("lat", "lon", "aqi", "value"):
            v = rec[k]
            rec[k] = None if pd.isna(v) else float(v)
        out.append((json.dumps(rec, separators=(",", ":")), base_id, city))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--multiplier", type=int, default=1,
                    help="how many copies of the snapshot to send")
    ap.add_argument("--rate", type=float, default=0,
                    help="target records per second; 0 means unthrottled")
    ap.add_argument("--topic", default=os.getenv("KAFKA_TOPIC_AIR", "air_quality_events"))
    ap.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS",
                                                     "localhost:9092"))
    ap.add_argument("--events", default="data/raw_parquet/events")
    ap.add_argument("--no-send", action="store_true",
                    help="serialise without producing, to measure the harness ceiling")
    ap.add_argument("--replica-offset", type=int, default=0,
                    help="first replica index; parallel senders must not overlap, "
                         "or their event_ids collide and the deduplicator drops them")
    ap.add_argument("--report-every", type=float, default=2.0)
    ap.add_argument("--out", default=None, help="write a JSON summary here")
    a = ap.parse_args()

    tpl = build_templates(a.events)
    total = len(tpl) * a.multiplier
    print(f"snapshot {len(tpl)} records x {a.multiplier} = {total:,} to send")
    print(f"topic {a.topic} | bootstrap {a.bootstrap} | "
          f"rate {'unthrottled' if a.rate <= 0 else f'{a.rate:,.0f}/s'}"
          f"{' | NO-SEND (harness ceiling)' if a.no_send else ''}", flush=True)

    producer = None
    if not a.no_send:
        from kafka import KafkaProducer
        producer = KafkaProducer(
            bootstrap_servers=a.bootstrap,
            acks="all",
            linger_ms=5,
            batch_size=131072,
            buffer_memory=134217728,
            max_in_flight_requests_per_connection=5,
            retries=5,
        )

    sent = 0
    t0 = time.perf_counter()
    next_report = t0 + a.report_every
    for r in range(a.multiplier):
        suffix = f":r{a.replica_offset + r}"
        for body, base_id, city in tpl:
            ts = datetime.now(timezone.utc).isoformat()
            payload = (body.replace(EID, base_id + suffix)
                           .replace(MAT, ts)
                           .replace(IAT, ts)).encode()
            if producer is not None:
                producer.send(a.topic, value=payload, key=city.encode())
            sent += 1

            if a.rate > 0:
                behind = sent / a.rate - (time.perf_counter() - t0)
                if behind > 0:
                    time.sleep(behind)

            now = time.perf_counter()
            if now >= next_report:
                el = now - t0
                print(f"  {el:7.1f}s  sent {sent:>10,}  "
                      f"{sent / el:>10,.0f} rec/s  "
                      f"{100 * sent / total:5.1f}%", flush=True)
                next_report = now + a.report_every

    if producer is not None:
        producer.flush()
        producer.close()
    el = time.perf_counter() - t0

    print(f"\nsent {sent:,} records in {el:.1f} s = {sent / el:,.0f} rec/s"
          f"{' (serialisation only)' if a.no_send else ''}")
    summary = {"multiplier": a.multiplier, "target_rate": a.rate, "no_send": a.no_send,
               "records": sent, "seconds": el, "achieved_rate": sent / el,
               "topic": a.topic, "snapshot_records": len(tpl),
               "finished_at": datetime.now(timezone.utc).isoformat()}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"summary -> {a.out}")


if __name__ == "__main__":
    main()
