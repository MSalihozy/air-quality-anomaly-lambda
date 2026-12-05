"""Leave-one-region-out evaluation of geographic generalisation."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, pandas as pd, tensorflow as tf
tf.get_logger().setLevel("ERROR")
from sklearn.preprocessing import StandardScaler
from batch_layer.data_prep import prepare_dataset, CORE_FEATURES
from batch_layer.train_lstm_ae import make_sequences, build_lstm_autoencoder

REGIONS = {"Turkey": {"Istanbul","Ankara","Antalya","Erzurum","Konya","Bursa"},
           "Western Europe": {"Berlin","London"},
           "South Asia": {"Delhi","Mumbai"}}
SEEDS = [int(s) for s in os.getenv("LOCO_SEEDS", "42,43,44,45,46").split(",")]
EPOCHS, BATCH, PATIENCE, LR, SEQ = 200, 16, 20, 5e-4, 12

_, _, full = prepare_dataset()
full = full.copy(); full["event_time"] = pd.to_datetime(full["event_time"], utc=True)

def seqs_for(cities):
    sub = full[full["city"].isin(cities)].reset_index(drop=True)
    X, meta = make_sequences(sub, CORE_FEATURES, SEQ)
    return X, pd.to_datetime(meta["end_time"], utc=True).values if len(meta) else np.array([])

def run(Xtr, Xte, seed):
    tf.keras.utils.set_random_seed(seed)
    sc = StandardScaler().fit(Xtr.reshape(-1, Xtr.shape[2]))
    tr = sc.transform(Xtr.reshape(-1, Xtr.shape[2])).reshape(Xtr.shape)
    te = sc.transform(Xte.reshape(-1, Xte.shape[2])).reshape(Xte.shape)
    m = build_lstm_autoencoder(SEQ, Xtr.shape[2])
    m.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="mse")
    m.fit(tr, tr, epochs=EPOCHS, batch_size=BATCH, validation_data=(te, te), verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss",
                     patience=PATIENCE, restore_best_weights=True)])
    rec = m.predict(te, verbose=0)
    per_seq = np.mean(np.square(te - rec), axis=(1, 2))
    return float(np.mean(per_seq)), float(np.median(per_seq))

out = {}
for region, cities in REGIONS.items():
    Xr, tr_end = seqs_for(cities)
    Xo, _ = seqs_for(set().union(*[c for r, c in REGIONS.items() if r != region]))
    order = np.argsort(tr_end); Xr, tr_end = Xr[order], tr_end[order]
    split = tr_end[len(tr_end) // 2]
    gap = np.timedelta64(SEQ, "h")
    early = Xr[tr_end < split]
    late = Xr[tr_end >= split + gap]
    n = len(Xo)                      # both configurations train on n sequences
    k = min(len(early), n // 2)      # how much of the region the SEEN model gets
    rs = np.random.RandomState(0)
    print(f"\n=== {region} ===  held-out test {len(late)} | early {len(early)} | other regions {n}")

    res = {"n_test": int(len(late)), "n_train": int(n), "n_region_in_seen": int(k)}
    for label in ("unseen", "seen"):
        losses, meds = [], []
        for sd in SEEDS:
            if label == "unseen":
                Xtr = Xo
            else:
                keep = rs.choice(len(Xo), n - k, replace=False)
                Xtr = np.concatenate([Xo[keep], early[rs.choice(len(early), k, replace=False)]])
            mu, md = run(Xtr, late, sd)
            losses.append(mu); meds.append(md)
            print(f"  {label:7s} seed={sd}  n={len(Xtr):4d}  mean={mu:.4f}  median={md:.4f}")
        res[label] = {"mean_of_means": float(np.mean(losses)), "sd_of_means": float(np.std(losses)),
                      "mean_of_medians": float(np.mean(meds)), "sd_of_medians": float(np.std(meds))}
        print(f"  --> {label}: mean {res[label]['mean_of_means']:.4f} +/- {res[label]['sd_of_means']:.4f}"
              f" | median {res[label]['mean_of_medians']:.4f} +/- {res[label]['sd_of_medians']:.4f}")
    res["gap_mean"] = res["unseen"]["mean_of_means"] - res["seen"]["mean_of_means"]
    res["gap_median"] = res["unseen"]["mean_of_medians"] - res["seen"]["mean_of_medians"]
    print(f"  GAP mean {res['gap_mean']:+.4f} | GAP median {res['gap_median']:+.4f}")
    out[region] = res

json.dump(out, open("data/loco_results.json", "w"), indent=2)
print("\nKaydedildi: data/loco_results.json")
