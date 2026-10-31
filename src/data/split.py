"""Train/validation/test split of the windows and feature scaling (Step 5)."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config


def split_indices(y, seed=None, ratios=None):
    """Split window positions into train/val/test, stratified on the window label.

    Returns three sorted integer arrays (train, val, test).
    """
    seed = config.SEED if seed is None else seed
    train_r, val_r, test_r = ratios or config.SPLIT
    positions = np.arange(len(y))
    train, rest = train_test_split(
        positions, test_size=val_r + test_r, stratify=y, random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=test_r / (val_r + test_r), stratify=y[rest], random_state=seed
    )
    return np.sort(train), np.sort(val), np.sort(test)


def fit_scaler(X_train):
    """Fit a StandardScaler on the flows of the TRAIN windows only."""
    n_features = X_train.shape[-1]
    return StandardScaler().fit(X_train.reshape(-1, n_features))


def apply_scaler(scaler, X):
    """Scale windows of shape (n, window_size, n_features) with a fitted scaler."""
    shape = X.shape
    scaled = scaler.transform(X.reshape(-1, shape[-1]))
    return scaled.reshape(shape).astype("float32")
