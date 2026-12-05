"""Latent-dimension ablation repeated over several random seeds."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
tf.get_logger().setLevel("ERROR")
from sklearn.preprocessing import StandardScaler
from batch_layer.data_prep import prepare_dataset, CORE_FEATURES
from batch_layer.train_lstm_ae import make_sequences
from batch_layer.latent_ablation import build_ae_with_latent

SEEDS = [int(s) for s in os.getenv("LATENT_SEEDS", "42,43,44,45,46").split(",")]
DIMS = [2, 4, 8, 16]
SEQ, EPOCHS, BATCH, PATIENCE = 12, 200, 16, 20

tr_df, va_df, _ = prepare_dataset()
sc = StandardScaler()
tr_s, va_s = tr_df.copy(), va_df.copy()
tr_s[CORE_FEATURES] = sc.fit_transform(tr_df[CORE_FEATURES].values)
va_s[CORE_FEATURES] = sc.transform(va_df[CORE_FEATURES].values)
Xtr, _ = make_sequences(tr_s, CORE_FEATURES, SEQ)
Xva, _ = make_sequences(va_s, CORE_FEATURES, SEQ)
print(f"train {Xtr.shape[0]} | val {Xva.shape[0]} sequences\n")

out = {}
for d in DIMS:
    tl, vl, rt, ep = [], [], [], []
    for sd in SEEDS:
        tf.keras.utils.set_random_seed(sd)
        m = build_ae_with_latent(SEQ, Xtr.shape[2], d)
        h = m.fit(Xtr, Xtr, epochs=EPOCHS, batch_size=BATCH, validation_data=(Xva, Xva),
                  verbose=0, callbacks=[tf.keras.callbacks.EarlyStopping(
                      monitor="val_loss", patience=PATIENCE, restore_best_weights=True)])
        b = int(np.argmin(h.history["val_loss"]))
        t, v = h.history["loss"][b], h.history["val_loss"][b]
        tl.append(t); vl.append(v); rt.append(v / t); ep.append(b + 1)
        print(f"  latent={d:2d} seed={sd}  best epoch={b+1:3d}  train={t:.4f}  val={v:.4f}  ratio={v/t:.2f}")
    out[d] = {"n_params": int(m.count_params()),
              "val_mean": float(np.mean(vl)), "val_sd": float(np.std(vl)),
              "train_mean": float(np.mean(tl)), "train_sd": float(np.std(tl)),
              "ratio_mean": float(np.mean(rt)), "ratio_sd": float(np.std(rt)),
              "epoch_mean": float(np.mean(ep)), "val_all": vl, "ratio_all": rt}
    print(f"  --> latent={d}: val {np.mean(vl):.3f} +/- {np.std(vl):.3f} | "
          f"ratio {np.mean(rt):.2f} +/- {np.std(rt):.2f} | params {m.count_params()}\n")

json.dump(out, open("data/latent_ablation_seeds.json", "w"), indent=2)
print("Kaydedildi: data/latent_ablation_seeds.json")
