"""Volume-controlled replication of the geographic-diversity comparison.

Version A trains on non-Turkish cities only; Version B on all cities; Version C
on all cities but subsampled to A's sequence count, so C isolates diversity at
matched volume. All three are evaluated on the same non-Turkish validation
sequences, and the reported metric is the best-epoch validation loss.

The epoch budget matches the converged protocol used elsewhere in the project.
Under the earlier 200-epoch cap a d=8 autoencoder can still be improving at
epoch 460, so that cap truncated training rather than the stopping rule.
"""
import sys, os, json, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from sklearn.preprocessing import StandardScaler

from batch_layer.data_prep import prepare_dataset, CORE_FEATURES
from batch_layer.train_lstm_ae import make_sequences, build_lstm_autoencoder

TURKEY = {"Istanbul", "Ankara", "Antalya", "Erzurum", "Konya", "Bursa", "Canakkale"}
SEEDS = [int(s) for s in os.getenv("VOL_SEEDS", "42,43,44,45,46").split(",")]
EPOCHS = int(os.getenv("VOL_EPOCHS", "1200"))
PATIENCE = int(os.getenv("VOL_PATIENCE", "120"))
BATCH, LR = 16, 5e-4

train, val, _ = prepare_dataset()
val_noTR = val[~val["city"].isin(TURKEY)].reset_index(drop=True)


def egit(train_df, seed, n_alt=None):
    tf.keras.utils.set_random_seed(seed)
    sc = StandardScaler()
    tr = train_df.copy()
    tr[CORE_FEATURES] = sc.fit_transform(train_df[CORE_FEATURES].values)
    vl = val_noTR.copy()
    vl[CORE_FEATURES] = sc.transform(val_noTR[CORE_FEATURES].values)

    Xtr, _ = make_sequences(tr, CORE_FEATURES, 12)
    Xvl, _ = make_sequences(vl, CORE_FEATURES, 12)

    if n_alt is not None and len(Xtr) > n_alt:
        idx = np.random.RandomState(seed).choice(len(Xtr), n_alt, replace=False)
        Xtr = Xtr[idx]

    m = build_lstm_autoencoder(12, len(CORE_FEATURES))
    m.compile(optimizer=tf.keras.optimizers.Adam(LR), loss="mse")
    h = m.fit(Xtr, Xtr, epochs=EPOCHS, batch_size=BATCH,
              validation_data=(Xvl, Xvl), verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  monitor="val_loss", patience=PATIENCE,
                  restore_best_weights=True)])
    return len(Xtr), float(min(h.history["val_loss"])), len(h.history["loss"])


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


train_noTR = train[~train["city"].isin(TURKEY)].reset_index(drop=True)
# Scaling does not change the sequence count, so this needs no training run.
n_A = len(make_sequences(train_noTR, CORE_FEATURES, 12)[0])
print(f"Version A sequence count: {n_A}")
print(f"budget {EPOCHS} epochs, patience {PATIENCE}\n", flush=True)

LABEL = {"A": "347 seq, non-Turkish only", "B": "full coverage",
         "C": "matched volume, full diversity"}
sonuc, n_capped = {}, 0
for ad, df_, alt in [("A", train_noTR, None), ("B", train, None), ("C", train, n_A)]:
    kayiplar, epochs = [], []
    for s in SEEDS:
        n, v, ran = egit(df_, s, alt)
        cap = ran >= EPOCHS
        n_capped += cap
        kayiplar.append(v); epochs.append(ran)
        print(f"  {ad} seed={s}  n={n:>4}  ran={ran:>4}  val={v:.4f}"
              f"{'  CAP' if cap else ''}", flush=True)
    sonuc[ad] = {"n": n, "losses": kayiplar, "epochs": epochs,
                 "mean": float(np.mean(kayiplar)), "std": float(np.std(kayiplar)),
                 "min": float(np.min(kayiplar)), "max": float(np.max(kayiplar)),
                 "n_capped": int(sum(1 for e in epochs if e >= EPOCHS))}
    print(f"  --> {ad} ({LABEL[ad]}): {sonuc[ad]['mean']:.4f} "
          f"+/- {sonuc[ad]['std']:.4f}\n", flush=True)

json.dump({"epochs": EPOCHS, "patience": PATIENCE, "seeds": SEEDS,
           "n_capped": n_capped, **sonuc},
          open("data/volume_control_results.json", "w"), indent=2)

a, b, c = (sonuc[k]["mean"] for k in ("A", "B", "C"))
print("=" * 62)
print(f"{'config':<34}{'n':>6}{'val mean':>10}{'sd':>8}")
for ad, nseq in (("A", sonuc['A']['n']), ("C", sonuc['C']['n']), ("B", sonuc['B']['n'])):
    print(f"{ad + ' (' + LABEL[ad] + ')':<34}{nseq:>6}"
          f"{sonuc[ad]['mean']:>10.4f}{sonuc[ad]['std']:>8.4f}")
print("-" * 62)
print(f"diversity effect at matched volume (A->C): {(1 - c / a) * 100:+.1f}%"
      f"   permutation p = {perm_p(sonuc['A']['losses'], sonuc['C']['losses']):.4f}")
print(f"volume effect at full diversity   (C->B): {(1 - b / c) * 100:+.1f}%"
      f"   permutation p = {perm_p(sonuc['C']['losses'], sonuc['B']['losses']):.4f}")
print(f"combined                          (A->B): {(1 - b / a) * 100:+.1f}%"
      f"   permutation p = {perm_p(sonuc['A']['losses'], sonuc['B']['losses']):.4f}")
pooled = np.std(sonuc['A']['losses'] + sonuc['B']['losses'])
print(f"\nA-B difference {abs(a - b):.4f} against pooled sd {pooled:.4f}")
wins = sum(1 for x, y in zip(sonuc['B']['losses'], sonuc['A']['losses']) if x < y)
print(f"seed-matched: Version B beat Version A in {wins} of {len(SEEDS)} runs")
if n_capped:
    print(f"WARNING: {n_capped} run(s) hit the {EPOCHS}-epoch cap and are not converged.")
print("Saved: data/volume_control_results.json")
