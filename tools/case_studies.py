"""Extract the material for both case studies from the reproducible scored index."""
import pandas as pd

pd.set_option("display.width", 200)
sc = pd.read_parquet("data/raw_parquet/scored")
sc["event_time"] = pd.to_datetime(sc["event_time"], utc=True)
sc = sc.sort_values("event_time")
a = sc["is_anomaly_if"].fillna(False).astype(bool)
b = sc["is_anomaly_lstm"].fillna(False).astype(bool)
COLS = ["station_name", "event_time", "pm25", "pm10", "co", "if_score", "lstm_mse"]

print("=" * 110)
print("A) INTERSECTION  (both paradigms)")
print("=" * 110)
print(sc[a & b][COLS].to_string(index=False))

print("\n" + "=" * 110)
print("B) ONLY-LSTM  (candidates for Case Study 1)")
print("=" * 110)
print(sc[~a & b][COLS].to_string(index=False))

print("\n" + "=" * 110)
print("C) MUMBAI POWAI capped records")
print("=" * 110)
p = sc[sc["station_name"].astype(str).str.contains("Powai", na=False)].copy()
cap = p[(p["pm25"] >= 758) | (p["pm10"] >= 999)].copy()
# A capped record belongs to a continuous run when the previous hour was also capped.
gap = cap["event_time"].diff() > pd.Timedelta(hours=1, minutes=30)
cap["run"] = gap.cumsum()
print(f"Powai records {len(p)} | capped {len(cap)} | capped and LSTM-scored "
      f"{int(cap['lstm_mse'].notna().sum())}")
for r, g in cap.groupby("run"):
    sc_g = g[g["lstm_mse"].notna()]
    kind = "continuous" if len(g) >= 3 else "intermittent"
    print(f"\n  run {r} ({kind}): {len(g)} records, "
          f"{g['event_time'].min():%m-%d %H:%M} .. {g['event_time'].max():%m-%d %H:%M}")
    print(f"    IF score   {g['if_score'].min():.3f} .. {g['if_score'].max():.3f}")
    if len(sc_g):
        gb = sc_g["is_anomaly_lstm"].fillna(False).astype(bool)
        ga = sc_g["is_anomaly_if"].fillna(False).astype(bool)
        print(f"    LSTM MSE   {sc_g['lstm_mse'].min():.3f} .. {sc_g['lstm_mse'].max():.3f}"
              f"  (scored {len(sc_g)}/{len(g)})")
        print(f"    flags      intersection {int((ga & gb).sum())} | "
              f"only IF {int((ga & ~gb).sum())} | only LSTM {int((~ga & gb).sum())} | "
              f"neither {int((~ga & ~gb).sum())}")
    else:
        print("    LSTM MSE   not scored (no complete 12-hour sequence)")

print("\n" + "=" * 110)
print("D) DELHI SATYAWATI (the station used in the published Case Study 1)")
print("=" * 110)
s = sc[sc["station_name"].astype(str).str.contains("Satyawati", na=False)]
ss = s[s["lstm_mse"].notna()]
print(f"records {len(s)} | LSTM-scored {len(ss)} | LSTM-flagged "
      f"{int(s['is_anomaly_lstm'].fillna(False).sum())} | IF-flagged "
      f"{int(s['is_anomaly_if'].fillna(False).sum())}")
if len(ss):
    print(f"LSTM MSE range {ss['lstm_mse'].min():.3f} .. {ss['lstm_mse'].max():.3f}")
    print("\ntop 6 by LSTM MSE:")
    print(ss.nlargest(6, "lstm_mse")[COLS + ["is_anomaly_if", "is_anomaly_lstm"]]
          .to_string(index=False))
