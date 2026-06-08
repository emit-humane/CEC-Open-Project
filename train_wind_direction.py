"""
Train the M64RN4 ResNet wind-direction model.

Reads dl_dataset.npz (from build_dl_dataset.py) and trains with the aliasing
loss, Adam (lr 1e-3), batch 64, and early stopping (patience 15) -- the exact
recipe of Zanchetta & Zecchetto (2020), Sec. 3.1. Saves models/m64rn4.keras.

Usage
-----
    python train_wind_direction.py            # CPU works; GPU strongly advised
    python train_wind_direction.py --epochs 200 --data dl_dataset.npz
"""

import os
import argparse
import numpy as np

from wind_direction_dl import build_resnet, aliasing_loss, DEFAULT_MODEL_PATH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dl_dataset.npz")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=DEFAULT_MODEL_PATH)
    args = ap.parse_args()

    import tensorflow as tf

    d = np.load(args.data)
    X, theta = d["X"], d["theta"]
    print(f"dataset: X={X.shape}  theta={theta.shape}")

    # 90/10 train/dev split (paper Sec. 3.1)
    n = len(X)
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    cut = int(0.9 * n)
    tr, dv = idx[:cut], idx[cut:]

    model = build_resnet()
    model.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss=aliasing_loss)
    model.summary()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cbs = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15,
                                         restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(args.out, monitor="val_loss",
                                           save_best_only=True),
    ]
    model.fit(X[tr], theta[tr], validation_data=(X[dv], theta[dv]),
              epochs=args.epochs, batch_size=args.batch, callbacks=cbs, verbose=2)
    model.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
