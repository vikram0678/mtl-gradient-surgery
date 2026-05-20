# data_utils.py

import numpy as np
import tensorflow as tf

# Synthetic data generation

def make_synthetic_dataset(
    n_samples: int = 5000,
    n_features: int = 20,
    random_seed: int = 42,
):
    """
    Create a synthetic multi-task dataset.

    Returns:
        X      : float32 array (n_samples, n_features) – normalised features
        y_a    : float32 array (n_samples, 1)          – Task A binary labels
        y_b    : float32 array (n_samples, 1)          – Task B binary labels
    """
    rng = np.random.default_rng(random_seed)

    X = rng.standard_normal((n_samples, n_features)).astype(np.float32)

    # Task A: depends mainly on first half of features
    w_a = rng.standard_normal(n_features).astype(np.float32)
    w_a[n_features // 2 :] *= 0.1          # downweight second half
    logit_a = X @ w_a + rng.standard_normal(n_samples).astype(np.float32) * 0.5
    y_a = (logit_a > 0).astype(np.float32).reshape(-1, 1)

    # Task B: depends mainly on second half of features (competing with A)
    w_b = rng.standard_normal(n_features).astype(np.float32)
    w_b[: n_features // 2] *= 0.1          # downweight first half
    logit_b = X @ w_b + rng.standard_normal(n_samples).astype(np.float32) * 0.5
    y_b = (logit_b > 0).astype(np.float32).reshape(-1, 1)

    # Normalise features
    mean = X.mean(axis=0, keepdims=True)
    std  = X.std(axis=0,  keepdims=True) + 1e-8
    X = (X - mean) / std

    return X, y_a, y_b

# tf.data pipeline

def build_tf_datasets(
    n_samples: int = 5000,
    n_features: int = 20,
    batch_size: int = 64,
    val_split: float = 0.2,
    random_seed: int = 42,
):
    """
    Build train and validation tf.data.Dataset objects.

    Each batch yields: (X_batch, (y_a_batch, y_b_batch))

    Returns:
        train_ds   : tf.data.Dataset
        val_ds     : tf.data.Dataset
        n_features : int   (handy for building the model)
        n_train    : int
        n_val      : int
    """
    X, y_a, y_b = make_synthetic_dataset(n_samples, n_features, random_seed)

    n_val   = int(n_samples * val_split)
    n_train = n_samples - n_val

    X_train,  X_val  = X[:n_train],  X[n_val:]
    ya_train, ya_val = y_a[:n_train], y_a[n_val:]
    yb_train, yb_val = y_b[:n_train], y_b[n_val:]

    train_ds = (
        tf.data.Dataset
        .from_tensor_slices((X_train, (ya_train, yb_train)))
        .shuffle(n_train, seed=random_seed)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset
        .from_tensor_slices((X_val, (ya_val, yb_val)))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_ds, val_ds, n_features, n_train, n_val
