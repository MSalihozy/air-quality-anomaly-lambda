#!/usr/bin/env python3
"""Reduce the standalone-cluster scaling runs to one table, and group repeats.

Two throughput figures are reported because they answer different questions.

  rec_s_drain  persisted records divided by the elapsed time at which consumer
               lag first reached zero. It carries each run's query-start cost,
               which is the same in every configuration and therefore dilutes
               the ratio between configurations.

  rec_s_batch  records processed by the raw-events query divided by the span
               from the first batch's start to the last batch's end. Startup
               is excluded and the clock is the engine's own, in milliseconds.
               `cov` is the share of persisted records that span accounts for;
               below about 0.99 the polling loop missed batches and the figure
               must not be used.
"""
import datetime as dt
import glob, json, os, re, sys
import pandas as pd

POLL = re.compile(r"^\s*([\d.]+)s\s+in\s+([\d,]+)\s+([\d,]+) rec/s\s+lag\s+([\d,]+)")


def num(s):
    return int(s.replace(",", ""))


def ts(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def parse_log(path):
    polls = []
    if not os.path.exists(path):
        return polls
    with open(path, errors="replace") as fh:
        for line in fh:
            m = POLL.match(line)
            if m:
                polls.append({"t": float(m.group(1)), "in": num(m.group(2)),
                              "lag": num(m.group(4))})
    return polls


def parse_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("event") in ("run_start", "run_end"):
                continue
            rows.append(r)
    return rows


def persisted(tag):
    fs = glob.glob(f"data/raw_parquet/events_{tag}/**/*.parquet", recursive=True)
    if not fs:
        return 0, 0
    return len(fs), sum(len(pd.read_parquet(f, columns=[])) for f in fs)


def batch_window(rows, qmatch):
    """One entry per batch id; a later poll of the same batch supersedes an
    earlier one, because trigger_execution_ms is only final once the batch is."""
    best = {}
    for r in rows:
        if qmatch not in (r.get("query") or ""):
            continue
        bid = r.get("batch_id")
        if bid is None or not r.get("batch_timestamp"):
            continue
        best[bid] = r
    if not best:
        return None, None, 0
    starts = [ts(r["batch_timestamp"]) for r in best.values()]
    ends = [ts(r["batch_timestamp"]) + (r.get("trigger_execution_ms") or 0) / 1000.0
            for r in best.values()]
    total = sum(r.get("num_input_rows") or 0 for r in best.values())
    return total, max(ends) - min(starts), len(best)


def mx(rs, k):
    vs = [r.get(k) for r in rs if r.get(k) is not None]
    return max(vs) if vs else None


def report(tag):
    polls = parse_log(f"data/bench/{tag}.log")
    rows = parse_jsonl(f"data/bench/{tag}.jsonl")
    nfiles, nrows = persisted(tag)

    seen, t_lag0 = False, None
    for p in polls:
        if p["in"] > 0:
            seen = True
        if seen and p["lag"] == 0 and t_lag0 is None:
            t_lag0 = p["t"]

    total, span, nb = batch_window(rows, "raw")
    raw = [r for r in rows if "raw" in (r.get("query") or "")]
    st = mx(raw, "state_memory_bytes")
    m = re.match(r"w(\d+)_c(\d+)_", tag)
    w, c = (int(m.group(1)), int(m.group(2))) if m else (None, None)

    return {
        "tag": tag, "workers": w, "cores": (w * c) if w else None,
        "rows": nrows, "files": nfiles, "batches": nb,
        "cov": round(total / nrows, 3) if (total and nrows) else None,
        "span_s": round(span, 1) if span else None,
        "rec_s_batch": round(total / span) if (total and span) else None,
        "t_lag0_s": t_lag0,
        "rec_s_drain": round(nrows / t_lag0) if (t_lag0 and nrows) else None,
        "max_lag": max((p["lag"] for p in polls), default=0),
        "state_rows": mx(raw, "state_rows_total"),
        "state_mb": round(st / 1e6, 1) if st else None,
    }


if __name__ == "__main__":
    tags = sys.argv[1:] or sorted(
        os.path.basename(p)[:-6] for p in glob.glob("data/bench/w*_c*_m*.jsonl"))
    df = pd.DataFrame([report(t) for t in tags])
    pd.set_option("display.width", 240, "display.max_columns", 60)
    print(df.to_string(index=False))

    reps = df[df.tag.str.contains(r"_p1_r\d+$", regex=True)]
    if len(reps):
        g = reps.groupby(["workers", "cores"]).agg(
            n=("rec_s_batch", "size"),
            cov_min=("cov", "min"),
            rows_min=("rows", "min"),
            batch_mean=("rec_s_batch", "mean"), batch_sd=("rec_s_batch", "std"),
            drain_mean=("rec_s_drain", "mean"), drain_sd=("rec_s_drain", "std"),
        ).round(0)
        print("\n=== repeated series (_p1_r*) ===")
        print(g.to_string())
        base = g["batch_mean"].iloc[0]
        print("\nspeedup vs 1 worker (batch clock):")
        for (w, c), r in g.iterrows():
            print(f"  {w} worker / {c} cores: {r['batch_mean']/base:.2f}x")
    df.to_csv("data/bench/cluster_scaling.csv", index=False)
    print("\nwrote data/bench/cluster_scaling.csv")
