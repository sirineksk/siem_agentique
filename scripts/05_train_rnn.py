"""Train the RNN agent (Step 7).

Run from the project root:  python scripts/05_train_rnn.py
Options: --cell simple|lstm|gru (default simple), --epochs N (default 15)
Needs the outputs of scripts/03_make_windows.py.
Outputs: models/rnn.keras, models/rnn_meta.json,
reports/rnn_training_curve.png, reports/rnn_confusion.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

import config  # noqa: E402
from src.agents.rnn_agent import META_FILE, MODEL_FILE, best_threshold, build_model  # noqa: E402

SLOW_EPOCH_SECONDS = 120


def load_split(name):
    """Load the scaled windows of one split."""
    data = np.load(config.DATA_PROCESSED / f"windows_{name}.npz")
    return data["X"], data["y"].astype("float32")


def metrics(y_true, y_pred):
    """Accuracy, precision, recall and F1 of the attack class."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


class EpochTimer:
    """Keras callback that records the duration of each epoch."""

    def __new__(cls):
        """Return a new timer callback (Keras is imported only when needed)."""
        from tensorflow import keras

        class _Timer(keras.callbacks.Callback):
            """Callback that stores the duration of every epoch in `durations`."""

            def __init__(self):
                """Start with no recorded duration."""
                super().__init__()
                self.durations = []

            def on_epoch_begin(self, epoch, logs=None):
                """Remember the time at which the epoch starts."""
                self._start = time.time()

            def on_epoch_end(self, epoch, logs=None):
                """Store the duration of the epoch that just ended."""
                self.durations.append(time.time() - self._start)

        return _Timer()


def plot_training_curve(history, path):
    """Save the loss and validation loss curves."""
    plt.figure(figsize=(6, 4))
    plt.plot(history.history["loss"], label="train loss")
    plt.plot(history.history["val_loss"], label="validation loss")
    plt.xlabel("epoch")
    plt.ylabel("binary cross-entropy")
    plt.title("RNN training curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_confusion(matrix, path):
    """Save the confusion matrix of the test set as an image."""
    plt.figure(figsize=(4, 4))
    plt.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        plt.text(j, i, str(value), ha="center", va="center")
    plt.xticks([0, 1], ["normal", "attack"])
    plt.yticks([0, 1], ["normal", "attack"])
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.title("RNN confusion matrix (test)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def main():
    """Train, choose the threshold on validation, evaluate on test, save everything."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", choices=("simple", "lstm", "gru"), default="simple")
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()

    from tensorflow import keras

    keras.utils.set_random_seed(config.SEED)  # seeds python, numpy and tensorflow

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")

    if config.MAX_WINDOWS_TRAIN is not None and len(X_train) > config.MAX_WINDOWS_TRAIN:
        keep = np.random.default_rng(config.SEED).permutation(len(X_train))[: config.MAX_WINDOWS_TRAIN]
        X_train, y_train = X_train[keep], y_train[keep]
    print(f"Train {X_train.shape}  val {X_val.shape}  test {X_test.shape}  cell={args.cell}")

    weights = compute_class_weight("balanced", classes=np.array([0.0, 1.0]), y=y_train)
    class_weight = {0: float(weights[0]), 1: float(weights[1])}
    print(f"Class weights: {class_weight}")

    model = build_model(X_train.shape[-1], cell=args.cell)
    timer = EpochTimer()
    start = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=256,
        class_weight=class_weight,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            timer,
        ],
        verbose=2,
    )
    total = time.time() - start
    mean_epoch = float(np.mean(timer.durations))
    print(f"\nTotal training time: {total:.0f} s  ({len(timer.durations)} epochs, {mean_epoch:.1f} s per epoch)")
    if mean_epoch > SLOW_EPOCH_SECONDS:
        print("One epoch takes more than 2 minutes: reduce the data with MAX_WINDOWS_TRAIN before changing the model.")

    threshold, val_f1 = best_threshold(y_val, model.predict(X_val, batch_size=1024, verbose=0).ravel())
    print(f"Threshold chosen on validation: {threshold:.4f}  (validation F1 = {val_f1:.4f})")
    if val_f1 < 0.5 and args.cell == "simple":
        print("Validation F1 is below 0.5: try --cell lstm or --cell gru and document it.")

    test_pred = (model.predict(X_test, batch_size=1024, verbose=0).ravel() >= threshold).astype(int)
    test_metrics = metrics(y_test, test_pred)
    matrix = confusion_matrix(y_test, test_pred, labels=[0, 1])
    print("\nTest metrics:")
    for name, value in test_metrics.items():
        print(f"  {name:<10} {value:.4f}")
    print(f"Confusion matrix (rows = true, columns = predicted):\n{matrix}")

    config.MODELS_DIR.mkdir(exist_ok=True)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    model.save(config.MODELS_DIR / MODEL_FILE)
    meta = {
        "threshold": threshold,
        "validation_f1": val_f1,
        "cell": args.cell,
        "epochs_trained": len(timer.durations),
        "seconds_per_epoch": mean_epoch,
        "class_weight": class_weight,
        "seed": config.SEED,
        "test": test_metrics,
        "test_confusion_matrix": matrix.tolist(),
    }
    (config.MODELS_DIR / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    plot_training_curve(history, config.REPORTS_DIR / "rnn_training_curve.png")
    plot_confusion(matrix, config.REPORTS_DIR / "rnn_confusion.png")
    print(f"\nSaved {config.MODELS_DIR / MODEL_FILE}, {META_FILE} and the figures in {config.REPORTS_DIR}")


if __name__ == "__main__":
    main()
