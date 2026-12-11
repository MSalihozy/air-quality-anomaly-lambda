"""Leave-one-region-out evaluation of geographic generalisation.

Two corrections over the first version of this experiment:

  * Early stopping now monitors a slice held out of the TRAINING set. The
    first version monitored the held-out region itself, which let both
    configurations stop at their best test error and biased the reported
    reconstruction error downwards.
  * The epoch budget matches the converged protocol used elsewhere. Under the
    previous 200-epoch cap a d=8 autoencoder can still be improving at epoch
    460, so the cap truncated training rather than the stopping rule.

Both configurations train on the same number of sequences, so the comparison
isolates which regions are represented rather than how much data is used.
"""
import os, sys, json, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd, tensorflow as tf
tf.get_logger().setLevel("ERROR")
from sklearn.preprocessing import StandardScaler
from batch_layer.data_prep import prepare_dataset, CORE_FEATURES
from batch_layer.train_lstm_ae import make_sequences, build_lstm_autoencoder

REGIONS = {"Turkey": {"Istanbul", "Ankara", "Antalya", "Erzurum", "Konya", "Bursa"},
           "Western Europe": {"Berlin", "London"},
           "South Asia": {"Delhi", "Mumbai"}}
SEEDS = [int(s) for s in os.getenv("LOCO_SEEDS", "42,43,44,45,46").split(",")]
EPOCHS = int(os.getenv("LOCO_EPOCHS", "1200"))
PATIENCE = int(os.getenv("LOCO_PATIENCE", "120"))
VAL_FRAC = 0.15
BATCH, LR, SEQ = 16, 5e-4, 12

_, _, full = prepare_dataset()
full = full.copy()
full["event_time"] = pd.to_datetime(full["event_time"], utc=True)


def seqs_for(cities):
    sub = full[full["city"].isin(cities)].reset_index(drop=True)
    X, meta = make_sequences(sub, CORE_FEATURES, SEQ)
    return X, pd.to_datetime(meta["end_time"], utc=True).values if len(meta) else np.array([])

def run(Xtr, Xte, seed):
    """Fit on Xtr (minus an internal validation slice) and score Xte."""
    tf.keras.utils.set_random_seed(seed)
    rs = np.random.RandomState(seed)
    idx = rs.permutation(len(Xtr))
    n_val = max(8, int(round(VAL_FRAC * len(Xtr))))
    va, tr = Xtr[idx[:n_val]], Xtr[idx[n_val:]]

    flat = tr.reshape(-1, tr.shape[2])
    sc = StandardScaler().fit(flat)

    def prep(A):
        return sc.transform(A.reshape(-1, A.shape[2])).reshape(A.shape)

    trs, vas, tes = prep(tr), prep(va), prep(Xte)
    m = build_lstm_autoencoder(SEQ, tr.shape[2])
    m.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="mse")
    h = m.fit(trs, trs, epochs=EPOCHS, batch_size=BATCH,
              validation_data=(vas, vas), verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=PATIENCE, restore_best_weights=True)])
    per_seq = np.mean(np.square(tes - m.predict(tes, verbose=0)), axis=(1, 2))
    return float(np.mean(per_seq)), float(np.median(per_seq)), len(h.history["loss"])


def perm_p(a, b):
    """Exact two-sided permutation test on the difference of means."""
    a, b = np.asarray(a), np.asarray(b)
    obs = abs(a.mean() - b.mean())
    pool = np.concatenate([a, b])
    hit = tot = 0
    for c in itertools.combinations(range(len(pool)), len(a)):
        mask = np.zeros(len(pool), bool)
        mask[list(c)] = True
        if abs(pool[mask].mean() - pool[~mask].mean()) >= obs - 1e-12:
            hit += 1
        tot += 1
    return hit / tot


out, n_capped = {}, 0
for region, cities in REGIONS.items():
    Xr, tr_end = seqs_for(cities)
    Xo, _ = seqs_for(set().union(*[c for r, c in REGIONS.items() if r != region]))
    order = np.argsort(tr_end)
    Xr, tr_end = Xr[order], tr_end[order]
    split = tr_end[len(tr_end) // 2]
    gap = np.timedelta64(SEQ, "h")
    early = Xr[tr_end < split]
    late = Xr[tr_end >= split + gap]
    n = len(Xo)                      # both configurations train on n sequences
    k = min(len(early), n // 2)      # how much of the region the SEEN model gets
    rs = np.random.RandomState(0)
    print(f"\n=== {region} ===  held-out test {len(late)} | early {len(early)} | "
          f"other regions {n} | region share in SEEN {k}", flush=True)

    res = {"n_test": int(len(late)), "n_train": int(n), "n_region_in_seen": int(k)}
    store = {}
    for label in ("unseen", "seen"):
        means, meds = [], []
        for sd in SEEDS:
            if label == "unseen":
                Xtr = Xo
            else:
                keep = rs.choice(len(Xo), n - k, replace=False)
                Xtr = np.concatenate([Xo[keep],
                                      early[rs.choice(len(early), k, replace=False)]])
            mu, md, ran = run(Xtr, late, sd)
            cap = ran >= EPOCHS
            n_capped += cap
            means.append(mu); meds.append(md)
            print(f"  {label:7s} seed={sd}  n={len(Xtr):4d}  ran={ran:4d}  "
                  f"mean={mu:.4f}  median={md:.4f}"
                  f"{'  CAP' if cap else ''}", flush=True)
        store[label] = means
        res[label] = {"mean_of_means": float(np.mean(means)),
                      "sd_of_means": float(np.std(means)),
                      "mean_of_medians": float(np.mean(meds)),
                      "sd_of_medians": float(np.std(meds)),
                      "means_all": means, "medians_all": meds}
        print(f"  --> {label}: mean {np.mean(means):.4f} +/- {np.std(means):.4f}"
              f" | median {np.mean(meds):.4f} +/- {np.std(meds):.4f}", flush=True)
    res["gap_mean"] = res["unseen"]["mean_of_means"] - res["seen"]["mean_of_means"]
    res["gap_median"] = res["unseen"]["mean_of_medians"] - res["seen"]["mean_of_medians"]
    res["perm_p"] = perm_p(store["unseen"], store["seen"])
    sep = min(store["unseen"]) > max(store["seen"])
    res["complete_separation"] = bool(sep)
    print(f"  GAP mean {res['gap_mean']:+.4f} | GAP median {res['gap_median']:+.4f}"
          f" | permutation p = {res['perm_p']:.4f}"
          f" | complete separation: {'yes' if sep else 'no'}", flush=True)
    out[region] = res

print(f"\n{'region':<16}{'unseen':>10}{'seen':>10}{'gap':>10}{'p':>9}{'separated':>11}")
print("-" * 66)
for r, v in out.items():
    print(f"{r:<16}{v['unseen']['mean_of_means']:>10.4f}{v['seen']['mean_of_means']:>10.4f}"
          f"{v['gap_mean']:>+10.4f}{v['perm_p']:>9.4f}"
          f"{('yes' if v['complete_separation'] else 'no'):>11}")
print("-" * 66)
if n_capped:
    print(f"WARNING: {n_capped} run(s) hit the {EPOCHS}-epoch cap and are not converged.")
json.dump({"epochs": EPOCHS, "patience": PATIENCE, "val_frac": VAL_FRAC,
           "seeds": SEEDS, "n_capped": n_capped, "regions": out},
          open("data/loco_results.json", "w"), indent=2)
print("Saved: data/loco_results.json")
