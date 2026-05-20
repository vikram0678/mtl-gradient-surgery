# train_baseline.py

import os
import csv
import json
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from model import MTLModel
from data_utils import build_tf_datasets

# Config (override via environment variables)
EPOCHS         = int(os.getenv("EPOCHS",          20))
BATCH_SIZE     = int(os.getenv("BATCH_SIZE",      64))
LEARNING_RATE  = float(os.getenv("LEARNING_RATE", 1e-3))
VAL_SPLIT      = float(os.getenv("VALIDATION_SPLIT", 0.2))
RANDOM_SEED    = int(os.getenv("RANDOM_SEED",     42))
RESULTS_DIR    = os.getenv("RESULTS_DIR", "results")
MODELS_DIR     = os.getenv("MODELS_DIR",  "models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(MODELS_DIR, "baseline"), exist_ok=True)

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Data
print("▶  Loading data …")
train_ds, val_ds, n_features, n_train, n_val = build_tf_datasets(
    batch_size=BATCH_SIZE,
    val_split=VAL_SPLIT,
    random_seed=RANDOM_SEED,
)
print(f"   train={n_train}  val={n_val}  features={n_features}")

# Model, loss, optimiser
model     = MTLModel(input_dim=n_features)
optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
loss_fn   = tf.keras.losses.BinaryCrossentropy()

# Train step
@tf.function
def train_step(x, ya, yb):
    with tf.GradientTape() as tape:
        pred_a, pred_b = model(x, training=True)
        loss_a = loss_fn(ya, pred_a)
        loss_b = loss_fn(yb, pred_b)
        total  = loss_a + loss_b                   # add both losses — simple but gradients can conflict  

    grads = tape.gradient(total, model.trainable_variables)
    # Gradient clipping for stability
    grads, _ = tf.clip_by_global_norm(grads, 1.0)         # clip so training doesn't explode early on
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss_a, loss_b

# Evaluation helper
def evaluate(dataset):
    all_ya, all_yb   = [], []
    all_pa, all_pb   = [], []
    losses_a, losses_b = [], []

    for x_batch, (ya_batch, yb_batch) in dataset:
        pa, pb = model(x_batch, training=False)
        losses_a.append(float(loss_fn(ya_batch, pa)))
        losses_b.append(float(loss_fn(yb_batch, pb)))
        all_ya.extend(ya_batch.numpy().flatten().tolist())
        all_yb.extend(yb_batch.numpy().flatten().tolist())
        all_pa.extend((pa.numpy().flatten() > 0.5).astype(int).tolist())
        all_pb.extend((pb.numpy().flatten() > 0.5).astype(int).tolist())

    acc_a = accuracy_score(all_ya, all_pa)
    acc_b = accuracy_score(all_yb, all_pb)
    f1_a  = f1_score(all_ya, all_pa, zero_division=0)
    f1_b  = f1_score(all_yb, all_pb, zero_division=0)
    return (
        float(np.mean(losses_a)), float(np.mean(losses_b)),
        acc_a, acc_b, f1_a, f1_b,
    )

# CSV logger
csv_path = os.path.join(RESULTS_DIR, "baseline_metrics.csv")
fieldnames = [
    "epoch",
    "train_loss_a", "train_loss_b",
    "val_loss_a",   "val_loss_b",
    "val_acc_a",    "val_acc_b",
    "val_f1_a",     "val_f1_b",
]

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

# Training loop
print(f"\n▶  Training baseline for {EPOCHS} epochs …\n")

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    epoch_la, epoch_lb = [], []

    for x_batch, (ya_batch, yb_batch) in train_ds:
        la, lb = train_step(x_batch, ya_batch, yb_batch)
        epoch_la.append(float(la))
        epoch_lb.append(float(lb))

    val_la, val_lb, acc_a, acc_b, f1_a, f1_b = evaluate(val_ds)
    elapsed = time.time() - t0

    row = {
        "epoch":       epoch,
        "train_loss_a": round(float(np.mean(epoch_la)), 5),
        "train_loss_b": round(float(np.mean(epoch_lb)), 5),
        "val_loss_a":  round(val_la, 5),
        "val_loss_b":  round(val_lb, 5),
        "val_acc_a":   round(acc_a,  5),
        "val_acc_b":   round(acc_b,  5),
        "val_f1_a":    round(f1_a,   5),
        "val_f1_b":    round(f1_b,   5),
    }

    with open(csv_path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

    print(
        f"  Epoch {epoch:03d}/{EPOCHS} | "
        f"train_loss=({row['train_loss_a']:.4f}, {row['train_loss_b']:.4f}) | "
        f"val_acc=({acc_a:.3f}, {acc_b:.3f}) | "
        f"val_f1=({f1_a:.3f}, {f1_b:.3f}) | "
        f"{elapsed:.1f}s"
    )

# Save weights & final metrics
model.save_weights(os.path.join(MODELS_DIR, "baseline", "weights"))
print(f"\n✔  Weights saved to {MODELS_DIR}/baseline/")

# Write / update final_metrics.json
metrics_path = os.path.join(RESULTS_DIR, "final_metrics.json")
try:
    with open(metrics_path) as f:
        final = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    final = {}

final["baseline"] = {
    "task_a": {"accuracy": round(acc_a, 5), "f1_score": round(f1_a, 5)},
    "task_b": {"accuracy": round(acc_b, 5), "f1_score": round(f1_b, 5)},
}

with open(metrics_path, "w") as f:
    json.dump(final, f, indent=2)

print(f"✔  Metrics written to {metrics_path}")
print("✔  Baseline training complete.\n")
