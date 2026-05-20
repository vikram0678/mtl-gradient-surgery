# generate_model_summary.py

import os
import io

from model import MTLModel

RESULTS_DIR = os.getenv("RESULTS_DIR", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

OUTPUT_PATH = os.path.join(RESULTS_DIR, "model_architecture.txt")

# Build model with a representative input dimension
INPUT_DIM = 20
model = MTLModel(input_dim=INPUT_DIM)

# Force weight creation by calling the model once
import numpy as np
import tensorflow as tf
dummy = tf.zeros((1, INPUT_DIM))
_ = model(dummy, training=False)

# Capture summaries as strings 

def summary_to_str(m):
    buf = io.StringIO()
    m.summary(print_fn=lambda line: buf.write(line + "\n"))
    return buf.getvalue()

backbone_summary  = summary_to_str(model.backbone)
head_a_summary    = summary_to_str(model.head_a)
head_b_summary    = summary_to_str(model.head_b)

# MTLModel.summary() uses the sub-models, give it a concrete input spec
full_summary = summary_to_str(model)

divider = "=" * 70 + "\n"

full_text = (
    divider
    + "SHARED BACKBONE\n"
    + divider
    + backbone_summary + "\n"
    + divider
    + "TASK-A HEAD\n"
    + divider
    + head_a_summary + "\n"
    + divider
    + "TASK-B HEAD\n"
    + divider
    + head_b_summary + "\n"
    + divider
    + "FULL MTL MODEL\n"
    + divider
    + full_summary
)


print(full_text)


with open(OUTPUT_PATH, "w") as f:
    f.write(full_text)

print(f"\n✔  Architecture saved to {OUTPUT_PATH}")
