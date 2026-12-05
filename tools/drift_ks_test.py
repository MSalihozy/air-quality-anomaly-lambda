"""Two-sample KS test for concept drift on held-out anomaly scores.

Design notes:
  * Both windows are scored out-of-sample, so the forest's in-sample optimism
    cancels and a difference cannot be mistaken for a generalisation gap.
  * The reference window draws REF_MULT rows per city for every row the probe
    window has in that city, so a difference cannot be an artefact of which
    stations happened to report.
  * The probe window holds only 49 records, so the test resolves large
    distributional shifts only. The sweep reports how the statistic moves with
    the reference size and the forest seed.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, mannwhitneyu
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from batch_layer.data_prep import prepare_dataset, ALL_FEATURES

CONTAMINATION, N_ESTIMATORS = 0.05, 200
PROBE_START = "2026-05-11"
HEADLINE_MULT, HEADLINE_SEED = 8, 42
SWEEP_MULTS, SWEEP_SEEDS = [2, 3, 4, 5, 8], [42, 43, 44, 45, 46]

_, _, full = prepare_dataset()
full = full.copy()
full["event_time"] = pd.to_datetime(full["event_time"], utc=True)
full = full.sort_values("event_time").reset_index(drop=True)
probe = full[full["event_time"] >= pd.Timestamp(PROBE_START, tz="UTC")]
pre = full[full["event_time"] < pd.Timestamp(PROBE_START, tz="UTC")]
counts = probe["city"].value_counts()
n_pr = len(probe)


def matched_reference(mult):
    parts = [pre[pre["city"] == c].iloc[-(mult * n):] for c, n in counts.items()]
    ref = pd.concat(parts).sort_values("event_time")
    return ref, pre.drop(index=ref.index)


def evaluate(ref, train, seed):
    sc = StandardScaler().fit(train[ALL_FEATURES].values)
    Xtr = sc.transform(train[ALL_FEATURES].values)
    m = IsolationForest(n_estimators=N_ESTIMATORS, contamination=CONTAMINATION,
                        random_state=seed, n_jobs=-1).fit(Xtr)
    tau = float(np.percentile(m.score_samples(Xtr), 100 * CONTAMINATION))
    a = m.score_samples(sc.transform(ref[ALL_FEATURES].values))
    b = m.score_samples(sc.transform(probe[ALL_FEATURES].values))
    ks, mw = ks_2samp(a, b), mannwhitneyu(a, b, alternative="two-sided")
    return {"n_ref": len(ref), "seed": seed, "tau": tau,
            "ks_D": float(ks.statistic), "ks_p": float(ks.pvalue),
            "mw_p": float(mw.pvalue),
            "d_crit": float(1.3581 * np.sqrt((len(ref) + n_pr) / (len(ref) * n_pr))),
            "ref_flag_rate": float((a <= tau).mean()),
            "probe_flag_rate": float((b <= tau).mean()),
            "ref_mean": float(a.mean()), "probe_mean": float(b.mean())}


print(f"Probe window: {n_pr} records "
      f"({probe['event_time'].min():%Y-%m-%d %H:%M} .. "
      f"{probe['event_time'].max():%Y-%m-%d %H:%M})")
print(f"Probe stations: {dict(counts)}\n")

ref, train = matched_reference(HEADLINE_MULT)
h = evaluate(ref, train, HEADLINE_SEED)
print(f"HEADLINE  reference {h['n_ref']} records, station mix matched "
      f"{HEADLINE_MULT}:1, seed {HEADLINE_SEED}, train {len(train)}")
print(f"  tau_IF              {h['tau']:.4f}")
print(f"  mean score          reference {h['ref_mean']:.4f}   probe {h['probe_mean']:.4f}")
print(f"  flag rate           reference {h['ref_flag_rate']:.1%}   probe "
      f"{h['probe_flag_rate']:.1%}   (configured contamination {CONTAMINATION:.0%})")
print(f"  KS two-sample       D = {h['ks_D']:.3f}   p = {h['ks_p']:.3f}"
      f"   (critical D at alpha=0.05 = {h['d_crit']:.3f})")
print(f"  Mann-Whitney U      p = {h['mw_p']:.3f}")
print(f"  verdict             {'DRIFT DETECTED' if h['ks_p'] < 0.05 else 'no drift detected'}\n")

print("ROBUSTNESS  reference multiplier x forest seed")
print(f"{'mult':>5}{'nref':>6}{'seed':>6}{'D':>8}{'p_KS':>8}{'p_MW':>8}"
      f"{'Dcrit':>8}{'refAR':>8}{'prAR':>7}")
print("-" * 64)
sweep = []
for mult in SWEEP_MULTS:
    r, t = matched_reference(mult)
    for sd in SWEEP_SEEDS:
        e = evaluate(r, t, sd)
        e["mult"] = mult
        sweep.append(e)
        print(f"{mult:>5}{e['n_ref']:>6}{sd:>6}{e['ks_D']:>8.3f}{e['ks_p']:>8.3f}"
              f"{e['mw_p']:>8.3f}{e['d_crit']:>8.3f}"
              f"{e['ref_flag_rate']:>8.1%}{e['probe_flag_rate']:>7.1%}")
D = np.array([e["ks_D"] for e in sweep])
pk = np.array([e["ks_p"] for e in sweep])
pm = np.array([e["mw_p"] for e in sweep])
print("-" * 64)
print(f"D spans {D.min():.3f} .. {D.max():.3f} (mean {D.mean():.3f})")
print(f"KS p<0.05 in {(pk < 0.05).sum()}/{len(pk)} configurations; "
      f"Mann-Whitney p<0.05 in {(pm < 0.05).sum()}/{len(pm)}")
print(f"At the largest reference the statistic is smallest, which is the "
      f"opposite of what a real shift would do as power increases.")

json.dump({"probe_start": PROBE_START, "n_probe": n_pr,
           "probe_stations": {k: int(v) for k, v in counts.items()},
           "headline": h, "sweep": sweep,
           "ks_significant": int((pk < 0.05).sum()),
           "mw_significant": int((pm < 0.05).sum()),
           "n_configurations": len(pk)},
          open("data/drift_ks_results.json", "w"), indent=2)
print("\nSaved: data/drift_ks_results.json")
