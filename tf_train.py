"""The same CIFAR-10 CNN in TensorFlow/Keras, for a like-for-like comparison."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

MEAN = np.array([0.4914, 0.4822, 0.4465], dtype="float32")
STD = np.array([0.2470, 0.2435, 0.2616], dtype="float32")


def conv_block(x, c):
    for _ in range(2):
        x = layers.Conv2D(c, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)
    return layers.Dropout(0.25)(x)


def build_model(num_classes=10):
    inputs = keras.Input((32, 32, 3))
    # Augmentation layers are only active during training.
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomTranslation(4 / 32, 4 / 32)(x)
    for c in (32, 64, 128):
        x = conv_block(x, c)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes)(x)  # logits, like the PyTorch model
    return keras.Model(inputs, outputs)


def load_data(seed):
    (x_tr, y_tr), (x_te, y_te) = keras.datasets.cifar10.load_data()
    y_tr, y_te = y_tr.ravel(), y_te.ravel()
    prep = lambda x: (x.astype("float32") / 255.0 - MEAN) / STD
    x_tr, x_te = prep(x_tr), prep(x_te)

    idx = np.random.RandomState(seed).permutation(len(x_tr))
    val_idx, train_idx = idx[:5_000], idx[5_000:]
    return (x_tr[train_idx], y_tr[train_idx]), (x_tr[val_idx], y_tr[val_idx]), (x_te, y_te)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs/tensorflow")
    args = p.parse_args()

    keras.utils.set_random_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = load_data(args.seed)
    model = build_model()

    steps = (len(x_tr) // args.batch_size) * args.epochs
    lr = keras.optimizers.schedules.CosineDecay(args.lr, steps)
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    ckpt = keras.callbacks.ModelCheckpoint(
        str(out / "best.keras"), monitor="val_accuracy", save_best_only=True)
    start = time.time()
    hist = model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=args.epochs,
                     batch_size=args.batch_size, callbacks=[ckpt], verbose=2)

    model = keras.models.load_model(out / "best.keras")
    preds = model.predict(x_te, batch_size=256, verbose=0).argmax(1)
    test_acc = float((preds == y_te).mean())
    print(f"test accuracy: {test_acc:.4f}")

    np.save(out / "test_preds.npy", preds)
    np.save(out / "test_labels.npy", y_te)
    (out / "metrics.json").write_text(json.dumps(dict(
        framework="tensorflow", test_acc=test_acc,
        best_val_acc=float(max(hist.history["val_accuracy"])),
        params=int(model.count_params()),
        train_seconds=time.time() - start,
        history=[{k: float(v[i]) for k, v in hist.history.items()}
                 for i in range(len(hist.history["loss"]))]), indent=2))


if __name__ == "__main__":
    main()
