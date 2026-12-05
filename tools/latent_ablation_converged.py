"""Latent-dimension ablation over several seeds, trained to convergence.

The published ablation used a 200-epoch budget with patience 20. That budget
is binding for small latent dimensions: at d=2 the best epoch lands at 590 of
600 when the cap is lifted, so the original comparison stopped the small
bottlenecks before they converged while the large ones had already settled.
This script keeps every other hyper-parameter identical and only relaxes the
stopping rule, so each configuration trains until it stops improving. A run
that still ends at the cap is marked CAP and is not converged.
"""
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
DIMS = [int(s) for s in os.getenv("LATENT_DIMS", "2,4,8,16").split(",")]
EPOCHS = int(os.getenv("LATENT_EPOCHS", "1200"))
PATIENCE = int(os.getenv("LATENT_PATIENCE", "120"))
SEQ, BATCH = 12, 16

tr_df, va_df, _ = prepare_dataset()
sc = StandardScaler()
tr_s, va_s = tr_df.copy(), va_df.copy()
tr_s[CORE_FEATURES] = sc.fit_transform(tr_df[CORE_FEATURES].values)
va_s[CORE_FEATURES] = sc.transform(va_df[CORE_FEATURES].values)
Xtr, _ = make_sequences(tr_s, CORE_FEATURES, SEQ)
Xva, _ = make_sequences(va_s, CORE_FEATURES, SEQ)
print(f"train {Xtr.shape[0]} | val {Xva.shape[0]} sequences")
print(f"budget {EPOCHS} epochs, patience {PATIENCE}\n", flush=True)

out, n_capped = {}, 0
for d in DIMS:
    tl, vl, rt, ep, caps = [], [], [], [], []
    for sd in SEEDS:
        tf.keras.utils.set_random_seed(sd)
        m = build_ae_with_latent(SEQ, Xtr.shape[2], d)
        h = m.fit(Xtr, Xtr, epochs=EPOCHS, batch_size=BATCH,
                  validation_data=(Xva, Xva), verbose=0,
                  callbacks=[tf.keras.callbacks.EarlyStopping(
                      monitor="val_loss", patience=PATIENCE,
                      restore_best_weights=True)])
        ran = len(h.history["loss"])
        b = int(np.argmin(h.history["val_loss"]))
        t, v = h.history["loss"][b], h.history["val_loss"][b]
        cap = ran >= EPOCHS
        n_capped += cap
        tl.append(t); vl.append(v); rt.append(v / t); ep.append(b + 1); caps.append(cap)
        print(f"  latent={d:2d} seed={sd}  ran={ran:4d}  best epoch={b+1:4d}  "
              f"train={t:.4f}  val={v:.4f}  ratio={v/t:.2f}"
              f"{'   CAP (not converged)' if cap else ''}", flush=True)
    out[d] = {"n_params": int(m.count_params()),
              "val_mean": float(np.mean(vl)), "val_sd": float(np.std(vl)),
              "train_mean": float(np.mean(tl)), "train_sd": float(np.std(tl)),
              "ratio_mean": float(np.mean(rt)), "ratio_sd": float(np.std(rt)),
              "epoch_mean": float(np.mean(ep)), "n_capped": int(sum(caps)),
              "val_all": vl, "train_all": tl, "ratio_all": rt, "best_epoch_all": ep}
    print(f"  --> latent={d}: val {np.mean(vl):.3f} +/- {np.std(vl):.3f} | "
          f"train {np.mean(tl):.3f} | ratio {np.mean(rt):.2f} +/- {np.std(rt):.2f} | "
          f"params {m.count_params()} | capped {sum(caps)}/{len(SEEDS)}\n", flush=True)

print(f"{'latent':>7}{'params':>8}{'train':>9}{'val':>9}{'val sd':>9}"
      f"{'ratio':>8}{'epochs':>8}{'capped':>8}")
print("-" * 64)
for d in DIMS:
    o = out[d]
    print(f"{d:>7}{o['n_params']:>8}{o['train_mean']:>9.3f}{o['val_mean']:>9.3f}"
          f"{o['val_sd']:>9.3f}{o['ratio_mean']:>8.2f}{o['epoch_mean']:>8.0f}"
          f"{o['n_capped']:>8}")
print("-" * 64)
best = min(DIMS, key=lambda d: out[d]["val_mean"])
print(f"lowest mean validation loss: latent={best} "
      f"({out[best]['val_mean']:.3f} +/- {out[best]['val_sd']:.3f})")
if n_capped:
    print(f"WARNING: {n_capped} run(s) ended at the {EPOCHS}-epoch cap and are "
          f"not converged; raise LATENT_EPOCHS and re-run.")
json.dump({"epochs": EPOCHS, "patience": PATIENCE, "seeds": SEEDS,
           "results": {str(k): v for k, v in out.items()}, "n_capped": n_capped},
          open("data/latent_ablation_converged.json", "w"), indent=2)
print("Saved: data/latent_ablation_converged.json")
