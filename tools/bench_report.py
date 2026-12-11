"""Reduce one benchmark point to a single summary row.

Latency comes from the records themselves (latency_ms, written by the speed
layer), throughput and backlog from the per-batch progress log, and the offered
rate from the load generator's own summary. Keeping the three sources separate
matters: a run whose offered rate already sits below the harness ceiling but
whose backlog still grows is pipeline-bound, which is the distinction the
measurement exists to make.
"""
import argparse, csv, glob, json, os, sys

import pandas as pd

FIELDS = ["tag", "partitions", "cores", "multiplier", "trigger_s",
          "offered_rate", "records_sent", "records_persisted",
          "sustained_rate", "peak_rate",
          "lat_p50_ms", "lat_p95_ms", "lat_p99_ms", "lat_max_ms",
          "max_lag", "max_state_rows", "max_state_mb",
          "mean_trigger_ms", "max_trigger_ms", "batches", "run_seconds"]


def parse_tag(tag):
    """p4_c8_m10_t30 -> (4, 8, 10, 30)."""
    out = {}
    for part in tag.split("_"):
        if part and part[0] in "pcmt" and part[1:].isdigit():
            out[part[0]] = int(part[1:])
    return out.get("p"), out.get("c"), out.get("m"), out.get("t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bench-dir", default="data/bench")
    ap.add_argument("--events-dir", default=None,
                    help="defaults to data/raw_parquet/events_<tag>")
    ap.add_argument("--summary", default=None,
                    help="CSV to append to; defaults to <bench-dir>/summary.csv")
    a = ap.parse_args()

    events = a.events_dir or f"data/raw_parquet/events_{a.tag}"
    metrics = os.path.join(a.bench_dir, f"{a.tag}.jsonl")
    loadsum = os.path.join(a.bench_dir, f"load_{a.tag}.json")
    summary_csv = a.summary or os.path.join(a.bench_dir, "summary.csv")

    p, c, m, t = parse_tag(a.tag)
    row = {k: None for k in FIELDS}
    row.update({"tag": a.tag, "partitions": p, "cores": c,
                "multiplier": m, "trigger_s": t})

    # --- offered load ---
    if os.path.exists(loadsum):
        ls = json.load(open(loadsum))
        row["offered_rate"] = round(ls.get("achieved_rate", 0), 1)
        row["records_sent"] = ls.get("records")

    # --- latency, from the persisted records ---
    if glob.glob(os.path.join(events, "**", "*.parquet"), recursive=True):
        df = pd.read_parquet(events, columns=["latency_ms"])
        row["records_persisted"] = len(df)
        if len(df):
            q = df["latency_ms"].quantile([0.50, 0.95, 0.99])
            row["lat_p50_ms"] = round(q.loc[0.50], 1)
            row["lat_p95_ms"] = round(q.loc[0.95], 1)
            row["lat_p99_ms"] = round(q.loc[0.99], 1)
            row["lat_max_ms"] = round(df["latency_ms"].max(), 1)
    else:
        print(f"warning: no parquet under {events}", file=sys.stderr)

    # --- throughput and backlog, from the progress log ---
    if os.path.exists(metrics):
        recs, run_seconds = [], None
        for line in open(metrics):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("event") == "run_end":
                run_seconds = round(d.get("seconds", 0), 1)
            elif "query" in d:
                recs.append(d)
        raw = [d for d in recs if d.get("query") == "raw_events_sink"]
        use = raw or recs
        # Deduplicate by batch id: the loop polls faster than batches complete.
        seen, batches = set(), []
        for d in use:
            key = d.get("batch_id")
            if key is not None and key not in seen:
                seen.add(key)
                batches.append(d)
        active = [b for b in batches if (b.get("num_input_rows") or 0) > 0]
        rates = [b.get("processed_rows_per_second") or 0 for b in active]
        trig = [b.get("trigger_execution_ms") or 0 for b in active]
        lags = [d.get("offsets_behind_latest_max") for d in use
                if d.get("offsets_behind_latest_max") is not None]
        states = [d.get("state_rows_total") for d in use
                  if d.get("state_rows_total") is not None]
        mems = [d.get("state_memory_bytes") for d in use
                if d.get("state_memory_bytes") is not None]
        row["batches"] = len(active)
        row["run_seconds"] = run_seconds
        if rates:
            row["sustained_rate"] = round(pd.Series(rates).median(), 1)
            row["peak_rate"] = round(max(rates), 1)
        if trig:
            row["mean_trigger_ms"] = round(pd.Series(trig).mean(), 1)
            row["max_trigger_ms"] = round(max(trig), 1)
        if lags:
            row["max_lag"] = max(lags)
        if states:
            row["max_state_rows"] = max(states)
        if mems:
            row["max_state_mb"] = round(max(mems) / 1048576, 1)
    else:
        print(f"warning: no metrics at {metrics}", file=sys.stderr)

    width = max(len(k) for k in FIELDS) + 2
    for k in FIELDS:
        v = row[k]
        print(f"  {k:<{width}}{'' if v is None else v}")

    new = not os.path.exists(summary_csv)
    with open(summary_csv, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"\nappended -> {summary_csv}")


if __name__ == "__main__":
    main()
