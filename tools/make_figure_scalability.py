"""Three panels of the scalability study, drawn from data/bench/summary.csv.

Panel (a) is the only one that shows parallelism paying off; the other two exist
because the quantities they plot turned out not to depend on load at all, which
is itself the result.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CSV = "data/bench/summary.csv"
OUT = "figures/figure_scalability"
INK, ACC, WARN = "#1f2933", "#2b6cb0", "#b7791f"

df = pd.read_csv(CSV).drop_duplicates(subset="tag", keep="last")
base = df[(df.multiplier == 72) & (df.trigger_s == 30)]
cores = base[base.partitions == 4].sort_values("cores")
parts = base[base.cores == 4].sort_values("partitions")
cap = df[(df.trigger_s == 30) & (df.cores == 4) & (df.partitions == 4)] \
    .sort_values("offered_rate")
trig = df[(df.multiplier == 144) & (df.cores == 4)].sort_values("trigger_s")

fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
for a in ax:
    a.grid(alpha=0.25, linewidth=0.6)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)

# (a) batch execution time against parallelism
a = ax[0]
a.plot(cores.cores, cores.mean_trigger_ms / 1000, "o-", color=ACC,
       label="cores (4 partitions)")
a.plot(parts.partitions, parts.mean_trigger_ms / 1000, "s--", color=WARN,
       label="partitions (4 cores)")
a.set_xscale("log", base=2)
a.set_xticks([1, 2, 4, 8])
a.set_xticklabels(["1", "2", "4", "8"])
a.set_xlabel("Executor cores / topic partitions")
a.set_ylabel("Mean batch execution (s)")
a.set_title("(a) Parallelism, at 8,000 rec/s", fontsize=10)
a.set_ylim(0, 7.2)
a.legend(frameon=False, fontsize=8)

# (b) batch execution and dedup state against offered load
a = ax[1]
a.plot(cap.offered_rate / 1000, cap.mean_trigger_ms / 1000, "o-", color=ACC)
a.axhline(30, color=INK, linestyle=":", linewidth=1)
a.text(8, 27.5, "30 s trigger budget", fontsize=8, color=INK)
a.set_xlabel("Offered load (thousand rec/s)")
a.set_ylabel("Mean batch execution (s)", color=ACC)
a.tick_params(axis="y", colors=ACC)
a.set_ylim(0, 32)
a.set_title("(b) Load: compute is idle, state is not", fontsize=10)
b = a.twinx()
b.plot(cap.offered_rate / 1000, cap.max_state_mb / 1024, "^--", color=WARN)
b.set_ylabel("Peak dedup state (GB)", color=WARN)
b.tick_params(axis="y", colors=WARN)
b.set_ylim(0, 3.2)
for s in ("top",):
    b.spines[s].set_visible(False)

# (c) latency against the trigger interval
a = ax[2]
a.plot(trig.trigger_s, trig.lat_p50_ms / 1000, "o-", color=ACC, label="p50")
a.plot(trig.trigger_s, trig.lat_p99_ms / 1000, "s-", color=WARN, label="p99")
lim = [0, 32]
a.plot(lim, [v / 2 for v in lim], ":", color=INK, linewidth=1)
a.text(16, 6.2, "trigger / 2", fontsize=8, color=INK, rotation=14)
a.set_xlabel("Trigger interval (s)")
a.set_ylabel("End-to-end latency (s)")
a.set_title("(c) Latency is set by the trigger", fontsize=10)
a.set_xlim(0, 32)
a.set_ylim(0, 32)
a.legend(frameon=False, fontsize=8)

fig.tight_layout()
import os
os.makedirs("figures", exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}.{ext}", dpi=200, bbox_inches="tight")
print(f"saved {OUT}.pdf / .png")
print(f"cores:   {list(cores.cores)} -> {[round(v/1000,2) for v in cores.mean_trigger_ms]}")
print(f"parts:   {list(parts.partitions)} -> {[round(v/1000,2) for v in parts.mean_trigger_ms]}")
print(f"load:    {[int(v) for v in cap.offered_rate]} -> state GB "
      f"{[round(v/1024,2) for v in cap.max_state_mb]}")
print(f"trigger: {list(trig.trigger_s)} -> p50 s "
      f"{[round(v/1000,2) for v in trig.lat_p50_ms]}")
