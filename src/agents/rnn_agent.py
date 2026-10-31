"""Sequence agent: an RNN gives one maliciousness score per window (Step 7)."""
import json

import numpy as np
from sklearn.metrics import precision_recall_curve

import config
from src.agents.messages import AgentMessage

MODEL_FILE = "rnn.keras"
META_FILE = "rnn_meta.json"
CELLS = ("simple", "lstm", "gru")


def build_model(n_features, window_size=None, cell="simple"):
    """Build and compile the RNN: Input(10, F) -> RNN(64) -> Dropout -> Dense(32) -> Dense(1).

    cell is 'simple' (SimpleRNN, the default) or 'lstm' / 'gru' (fallbacks
    if the SimpleRNN does not converge).
    """
    from tensorflow import keras

    window_size = window_size or config.WINDOW_SIZE
    recurrent = {"simple": keras.layers.SimpleRNN, "lstm": keras.layers.LSTM, "gru": keras.layers.GRU}[cell]
    model = keras.Sequential(
        [
            keras.Input(shape=(window_size, n_features)),
            recurrent(64),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def best_threshold(y_true, scores):
    """Return (threshold, f1) that maximizes F1 on the given labels and scores."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


class RNNAgent:
    """Loads the trained RNN and scores windows of scaled flows."""

    def __init__(self, model_path=None, meta_path=None):
        """Load models/rnn.keras and the threshold saved in models/rnn_meta.json."""
        from tensorflow import keras

        model_path = model_path or config.MODELS_DIR / MODEL_FILE
        meta_path = meta_path or config.MODELS_DIR / META_FILE
        if not (model_path.exists() and meta_path.exists()):
            raise FileNotFoundError(
                "RNN model not found: run 'python scripts/05_train_rnn.py' first."
            )
        self.model = keras.models.load_model(model_path)
        self.threshold = json.loads(meta_path.read_text())["threshold"]

    def score(self, windows):
        """Return one score in [0, 1] for each window of shape (n, 10, n_features)."""
        return self.model.predict(np.asarray(windows, dtype="float32"), batch_size=1024, verbose=0).ravel()

    def run(self, window_X, window_id):
        """Score one window of shape (10, n_features) and return an AgentMessage."""
        score = float(self.score(np.asarray(window_X)[None])[0])
        return AgentMessage(
            window_id=window_id,
            agent="rnn",
            score=score,
            label=int(score >= self.threshold),
            details={"threshold": self.threshold},
        )
