"""
Reproduces the quantities introduced in the third revision of the paper.

    python -m tools.revision_checks

Reads only the frozen snapshot, the released models and the JSON results
already in data/. Nothing is retrained except one Isolation Forest refit on
31 records (check 2), which takes under a second.
"""
import itertools
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from batch_layer.data_prep import (ALL_FEATURES, CORE_FEATURES, add_engineered_features,
                                   filter_complete_rows, impute_missing, long_to_wide,
                                   time_based_split)

warnings.filterwarnings("ignore")
D = "data"
TURKEY = {"Istanbul", "Ankara", "Antalya", "Erzurum", "Konya", "Bursa"}
REGIONS = {"Turkey": TURKEY, "Western Europe": {"Berlin", "London"},
           "South Asia": {"Delhi", "Mumbai"}}


def paired_p(a, b):
    """Exact two-sided paired permutation (sign-flip) test on the mean difference."""
    d = np.asarray(a, float) - np.asarray(b, float)
    obs, hit = abs(d.mean()), 0
    for s in itertools.product([1, -1], repeat=len(d)):
        if abs((d * np.array(s)).mean()) >= obs - 1e-12:
            hit += 1
    return hit / 2 ** len(d)


def wide_from(events):
    w = long_to_wide(events)
    w = add_engineered_features(w)
    w = filter_complete_rows(w, min_features=8)
    return impute_missing(w)


def head(t):
    print(f"\n-- {t} --")


ev = pd.read_parquet(f"{D}/raw_parquet/events")
ev["event_time"] = pd.to_datetime(ev["event_time"], utc=True)
ev["ingested_time"] = pd.to_datetime(ev["ingested_time"], utc=True)
w = wide_from(ev).sort_values(["station_id", "event_time"]).reset_index(drop=True)
ifm = joblib.load(f"{D}/models/isolation_forest.joblib")
ifs = joblib.load(f"{D}/models/if_scaler.joblib")

# 1) paired permutation tests --------------------------------------------------
head("1. Exact two-sided paired permutation tests (five matched seeds)")
print(f"floor with five pairs: 2/2^5 = {2 / 2 ** 5:.4f}")
lat = json.load(open(f"{D}/latent_ablation_converged.json"))["results"]
for a, b in [("2", "4"), ("8", "16"), ("4", "8")]:
    print(f"latent d={a} vs d={b}: p = {paired_p(lat[a]['val_all'], lat[b]['val_all']):.4f}")
vc = json.load(open(f"{D}/volume_control_results.json"))
for a, b in [("A", "C"), ("C", "B"), ("A", "B")]:
    print(f"volume control {a} vs {b}: p = {paired_p(vc[a]['losses'], vc[b]['losses']):.4f}")
lo = json.load(open(f"{D}/loco_results.json"))["regions"]
for r, v in lo.items():
    u, s = v["unseen"]["medians_all"], v["seen"]["medians_all"]
    print(f"LOCO {r} (medians): p = {paired_p(u, s):.4f} | "
          f"min(unseen)/max(seen) = {min(u) / max(s):.1f}")

# 2) initial-phase anomaly rate ------------------------------------------------
head("2. Isolation Forest refit on the earliest 31 filtered records")
early = w.sort_values("event_time").head(31)
X31 = StandardScaler().fit_transform(early[ALL_FEATURES].values)
m31 = IsolationForest(n_estimators=200, contamination=0.05, random_state=42).fit(X31)
k = int((m31.predict(X31) == -1).sum())
print(f"flagged {k} of 31 = {100 * k / 31:.2f}%  (attainable rates are multiples of 1/31)")

# 3) wall-clock span of twelve-record windows ---------------------------------
head("3. Wall-clock span of twelve-record windows")
spans = []
for _, g in w.groupby("station_id"):
    t = g["event_time"].values
    spans += [(t[i + 11] - t[i]) / np.timedelta64(1, "h") for i in range(len(t) - 11)]
spans = np.array(spans)
print(f"windows {len(spans)} | median span {np.median(spans):.0f} h | "
      f"exactly 11 h (twelve consecutive hours): {100 * (spans == 11).mean():.1f}%")

# 4) released Isolation Forest: train/validation anomaly-rate gap -------------
head("4. Released Isolation Forest: train/validation anomaly-rate gap")
meta = json.load(open(f"{D}/models/if_metadata.json"))
cut = pd.Timestamp(meta["trained_at"])
tr, va = time_based_split(wide_from(ev[ev["ingested_time"] <= cut]), val_fraction=0.2)
for name, d in [("train", tr), ("val", va)]:
    f = ifm.predict(ifs.transform(d[ALL_FEATURES].values)) == -1
    cap = ((d["pm25"] >= 500) | (d["pm10"] >= 500)).values
    pw = d["station_name"].str.contains("Powai", na=False).values
    bz = d["station_name"].str.contains("Beyaz", na=False).values
    art = cap | bz
    print(f"{name}: n={len(d)} flagged={f.sum()} ({100 * f.mean():.2f}%) | capped={cap.sum()} "
          f"({100 * cap.mean():.1f}% of rows) | capped&flagged={(f & cap).sum()} "
          f"(Powai {(f & cap & pw).sum()}) | Bursa Beyazit rows={bz.sum()} flagged={(f & bz).sum()} | "
          f"rate excl. capped and Beyazit {(f & ~art).sum()}/{(~art).sum()} = "
          f"{100 * (f & ~art).sum() / (~art).sum():.2f}%")
print(f"Turkish share of rows: train {tr['city'].isin(TURKEY).mean():.2f} | "
      f"val {va['city'].isin(TURKEY).mean():.2f}")
for c in ["Bursa", "Konya", "Antalya"]:
    nt, nv = (tr["city"] == c).sum(), (va["city"] == c).sum()
    print(f"  {c}: share of its records in validation {nv / (nt + nv):.2f}")


# 5) LOCO: record overlap between early and late portions ---------------------
head("5. Leave-one-region-out: records shared between test and early windows")
def windows(cities):
    out = []
    sub = w[w["city"].isin(cities)].sort_values(["station_id", "event_time"])
    for st, g in sub.groupby("station_id"):
        t = g["event_time"].values
        for i in range(len(t) - 11):
            out.append((t[i + 11], {(st, x) for x in t[i:i + 12]}))
    return sorted(out, key=lambda x: x[0])
for r, cities in REGIONS.items():
    ws = windows(cities)
    ends = np.array([e for e, _ in ws])
    split = ends[len(ends) // 2]
    early_recs = set().union(*[rec for e, rec in ws if e < split])
    late = [rec for e, rec in ws if e >= split + np.timedelta64(12, "h")]
    shared = [len(rec & early_recs) for rec in late]
    n = sum(1 for x in shared if x)
    print(f"{r}: test windows {len(late)} | sharing records with early windows {n} "
          f"| shared per window max {max(shared)}")

# 6) synthetic injection draw: negatives --------------------------------------
head("6. Synthetic injection draw (seed 42): unmodified windows")
np.random.seed(42)
counts = w.groupby("station_id").size()
valid = counts[counts >= 12].index.tolist()
seqs, att = [], 0
while len(seqs) < 60 and att < 1000:
    st = np.random.choice(valid)
    sdf = w[w["station_id"] == st].reset_index(drop=True)
    if len(sdf) < 12:
        att += 1
        continue
    i0 = np.random.randint(0, len(sdf) - 11)
    seqs.append(sdf.iloc[i0:i0 + 12].copy())
    att += 1
keys = [(s["station_id"].iloc[0], s["event_time"].iloc[0]) for s in seqs]
capw = [i for i, s in enumerate(seqs) if ((s["pm25"] >= 500) | (s["pm10"] >= 500)).any()]
print(f"windows drawn {len(seqs)} | drawn twice {len(keys) - len(set(keys))} | "
      f"containing capped readings {len(capw)}")
iff = np.array([ifm.predict(ifs.transform(s[ALL_FEATURES].values[-1:]))[0] == -1 for s in seqs])
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf  # noqa: E402
lm = tf.keras.models.load_model(f"{D}/models/lstm_autoencoder_full.keras", compile=False)
ls = joblib.load(f"{D}/models/lstm_scaler_full.joblib")
tau = json.load(open(f"{D}/models/lstm_metadata_full.json"))["threshold_p99"]
X = np.stack([ls.transform(s[CORE_FEATURES].values) for s in seqs])
lf = np.mean((X - lm.predict(X, verbose=0)) ** 2, axis=(1, 2)) > tau
for b, nm in enumerate(["spike", "drift", "flatline"]):
    sl = slice(20 * b, 20 * b + 20)
    print(f"{nm}: clean windows flagged by LSTM-AE {lf[sl].sum()} | by IF {iff[sl].sum()}")
for i in np.where(lf | iff)[0]:
    s = seqs[i]
    print(f"  window {i}: {s['station_name'].iloc[0]} | LSTM-AE {bool(lf[i])} | IF {bool(iff[i])} "
          f"| capped readings {int(((s['pm25'] >= 500) | (s['pm10'] >= 500)).sum())}")
bz = w[w["station_name"].str.contains("Beyaz", na=False)]
print(f"Bursa Beyazit Cad.: {len(bz)} records, distinct CO values {bz['co'].nunique()}")

# 7) Noida case-study windows -------------------------------------------------
head("7. Sector-1, Noida: span of the windows in the case-study table")
nd = w[w["station_name"].str.contains("Sector-1, Noida", na=False)].reset_index(drop=True)
sp = []
for hh in ["01:30", "02:30", "03:30", "08:30", "09:30", "10:30", "11:30"]:
    i = nd.index[nd["event_time"] == pd.Timestamp(f"2026-04-28 {hh}", tz="UTC")][0]
    sp.append((nd.loc[i, "event_time"] - nd.loc[i - 11, "event_time"]).total_seconds() / 3600)
print(f"window spans {min(sp):.0f} to {max(sp):.0f} h")

# 8) Mumbai Powai capped records without an LSTM score ------------------------
head("8. Mumbai Powai: capped records preceding the first twelve-record window")
pw = w[w["station_name"].str.contains("Powai", na=False)].reset_index(drop=True)
first11 = pw.iloc[:11]
c11 = first11[first11["pm25"] >= 758]
sc = ifm.score_samples(ifs.transform(c11[ALL_FEATURES].values))
print(f"tau_IF = {ifm.offset_:.4f}")
for (_, row), v in zip(c11.iterrows(), sc):
    print(f"  {row['event_time']:%m-%d %H:%M}  IF score {v:.4f}  flagged {v <= ifm.offset_}")
