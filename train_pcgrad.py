# train_pcgrad.py

import os
import csv
import json
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from model import MTLModel
from data_utils import build_tf_datasets

# Config

EPOCHS        = int(os.getenv("EPOCHS",           20))
BATCH_SIZE    = int(os.getenv("BATCH_SIZE",       64))
LEARNING_RATE = float(os.getenv("LEARNING_RATE",  1e-3))
VAL_SPLIT     = float(os.getenv("VALIDATION_SPLIT", 0.2))
RANDOM_SEED   = int(os.getenv("RANDOM_SEED",      42))
RESULTS_DIR   = os.getenv("RESULTS_DIR", "results")
MODELS_DIR    = os.getenv("MODELS_DIR",  "models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(MODELS_DIR, "pcgrad"), exist_ok=True)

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


# PCGrad helpers


def _flatten(grad_list):
    """Flatten a list of gradient tensors into a single 1-D tensor."""
    return tf.concat([tf.reshape(g, [-1]) for g in grad_list], axis=0)


def pcgrad_project(grad_a_list, grad_b_list):
    """
    Apply PCGrad projection to two lists of gradient tensors.

    For each pair (g_a, g_b):
        • If cosine_sim(g_a, g_b) < 0:
          g_a ← g_a − (dot(g_a, g_b) / ||g_b||²) * g_b
          g_b ← g_b − (dot(g_b, g_a) / ||g_a||²) * g_a
        • Otherwise keep g_a, g_b unchanged.

    Returns:
        (proj_a_list, proj_b_list, cosine_sim_scalar)
    """
    flat_a = _flatten(grad_a_list)
    flat_b = _flatten(grad_b_list)

    dot_ab = tf.reduce_sum(flat_a * flat_b)
    norm_a = tf.norm(flat_a) + 1e-12
    norm_b = tf.norm(flat_b) + 1e-12
    cosine_sim = dot_ab / (norm_a * norm_b)

    proj_a_list = []
    proj_b_list = []

    for g_a, g_b in zip(grad_a_list, grad_b_list):
        # Handle None gradients (e.g. frozen layers)
        if g_a is None or g_b is None:
            proj_a_list.append(g_a)
            proj_b_list.append(g_b)
            continue

        dot   = tf.reduce_sum(g_a * g_b)
        n_b2  = tf.reduce_sum(g_b * g_b) + 1e-12
        n_a2  = tf.reduce_sum(g_a * g_a) + 1e-12

        # Projection: remove the component of g_a along g_b (and vice-versa)
        g_a_proj = tf.cond(
            cosine_sim < 0.0,
            lambda: g_a - (dot / n_b2) * g_b,
            lambda: g_a,
        )
        g_b_proj = tf.cond(
            cosine_sim < 0.0,
            lambda: g_b - (dot / n_a2) * g_a,
            lambda: g_b,
        )
        proj_a_list.append(g_a_proj)
        proj_b_list.append(g_b_proj)

    return proj_a_list, proj_b_list, cosine_sim


 
# PCGrad train step  (not wrapped in @tf.function so we can log
# Python floats for the conflict CSV without XLA complications)
 

def train_step_pcgrad(x, ya, yb):
    # 1. Separate per-task gradients 
    with tf.GradientTape(persistent=True) as tape:      # need both task losses separately, so use persistent tape
        pred_a, pred_b = model(x, training=True)
        loss_a = loss_fn(ya, pred_a)
        loss_b = loss_fn(yb, pred_b)

    # Backbone gradients for each task independently
    grad_a_backbone = tape.gradient(loss_a, model.backbone.trainable_variables)
    grad_b_backbone = tape.gradient(loss_b, model.backbone.trainable_variables)

    # Head gradients (only updated by their own task loss)
    grad_head_a = tape.gradient(loss_a, model.head_a.trainable_variables)
    grad_head_b = tape.gradient(loss_b, model.head_b.trainable_variables)

    del tape   # release persistent tape

    #  2. PCGrad projection on backbone gradients 
    proj_a, proj_b, cosine_sim = pcgrad_project(grad_a_backbone, grad_b_backbone)

    # 3. Combine backbone gradients  
    final_backbone = [
        (ga + gb) if (ga is not None and gb is not None) else (ga or gb)
        for ga, gb in zip(proj_a, proj_b)
    ]

    # Gradient clipping for stability
    final_backbone, _ = tf.clip_by_global_norm(final_backbone, 1.0)
    grad_head_a, _    = tf.clip_by_global_norm(grad_head_a, 1.0)
    grad_head_b, _    = tf.clip_by_global_norm(grad_head_b, 1.0)

    # 4. Apply all gradients  
    all_vars = (
        model.backbone.trainable_variables
        + model.head_a.trainable_variables
        + model.head_b.trainable_variables
    )
    all_grads = final_backbone + grad_head_a + grad_head_b

    optimizer.apply_gradients(zip(all_grads, all_vars))

    return float(loss_a), float(loss_b), float(cosine_sim)


 
# Evaluation helper
 

def evaluate(dataset):
    all_ya, all_yb     = [], []
    all_pa, all_pb     = [], []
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


 
# CSV loggers
 
metrics_csv_path  = os.path.join(RESULTS_DIR, "pcgrad_metrics.csv")
conflict_csv_path = os.path.join(RESULTS_DIR, "gradient_conflict.csv")

metrics_fields  = [
    "epoch",
    "train_loss_a", "train_loss_b",
    "val_loss_a",   "val_loss_b",
    "val_acc_a",    "val_acc_b",
    "val_f1_a",     "val_f1_b",
]
conflict_fields = ["step", "cosine_similarity"]

with open(metrics_csv_path, "w", newline="") as f:
    csv.DictWriter(f, fieldnames=metrics_fields).writeheader()

with open(conflict_csv_path, "w", newline="") as f:
    csv.DictWriter(f, fieldnames=conflict_fields).writeheader()

 
# Training loop
 
print(f"\n▶  Training PCGrad model for {EPOCHS} epochs …\n")

global_step = 0

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    epoch_la, epoch_lb = [], []

    for x_batch, (ya_batch, yb_batch) in train_ds:
        global_step += 1
        la, lb, cos_sim = train_step_pcgrad(x_batch, ya_batch, yb_batch)
        epoch_la.append(la)
        epoch_lb.append(lb)

        # Log gradient conflict at every step
        with open(conflict_csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=conflict_fields).writerow(
                {"step": global_step, "cosine_similarity": round(cos_sim, 6)}
            )

    val_la, val_lb, acc_a, acc_b, f1_a, f1_b = evaluate(val_ds)
    elapsed = time.time() - t0

    row = {
        "epoch":        epoch,
        "train_loss_a": round(float(np.mean(epoch_la)), 5),
        "train_loss_b": round(float(np.mean(epoch_lb)), 5),
        "val_loss_a":   round(val_la, 5),
        "val_loss_b":   round(val_lb, 5),
        "val_acc_a":    round(acc_a,  5),
        "val_acc_b":    round(acc_b,  5),
        "val_f1_a":     round(f1_a,   5),
        "val_f1_b":     round(f1_b,   5),
    }

    with open(metrics_csv_path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=metrics_fields).writerow(row)

    print(
        f"  Epoch {epoch:03d}/{EPOCHS} | "
        f"train_loss=({row['train_loss_a']:.4f}, {row['train_loss_b']:.4f}) | "
        f"val_acc=({acc_a:.3f}, {acc_b:.3f}) | "
        f"val_f1=({f1_a:.3f}, {f1_b:.3f}) | "
        f"{elapsed:.1f}s"
    )

 
# Save weights & final metrics
 
model.save_weights(os.path.join(MODELS_DIR, "pcgrad", "weights"))
print(f"\n✔  Weights saved to {MODELS_DIR}/pcgrad/")

metrics_path = os.path.join(RESULTS_DIR, "final_metrics.json")
try:
    with open(metrics_path) as f:
        final = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    final = {}

final["pcgrad"] = {
    "task_a": {"accuracy": round(acc_a, 5), "f1_score": round(f1_a, 5)},
    "task_b": {"accuracy": round(acc_b, 5), "f1_score": round(f1_b, 5)},
}

with open(metrics_path, "w") as f:
    json.dump(final, f, indent=2)

print(f"✔  Metrics written to {metrics_path}")
print("✔  PCGrad training complete.\n")
