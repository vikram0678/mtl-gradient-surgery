# model.py

import tensorflow as tf
from tensorflow.keras import layers, Model

# Shared Backbone

def build_backbone(input_dim: int, name: str = "shared_backbone") -> Model:
    """
    A simple fully-connected backbone.

    Args:
        input_dim: Number of input features.
        name:      Keras model name.

    Returns:
        A tf.keras.Model that maps (batch, input_dim) → (batch, 128).
    """
    inp = tf.keras.Input(shape=(input_dim,), name="input")

    x = layers.Dense(256, name="fc1")(inp)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.Dropout(0.3, name="drop1")(x)

    x = layers.Dense(128, name="fc2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.ReLU(name="relu2")(x)
    x = layers.Dropout(0.3, name="drop2")(x)

    x = layers.Dense(64, name="shared_repr")(x)
    x = layers.ReLU(name="relu3")(x)

    return Model(inputs=inp, outputs=x, name=name)

# Task-specific Head

def build_task_head(
    repr_dim: int = 64,
    num_classes: int = 1,
    name: str = "task_head",
) -> Model:
    """
    A small classification head that sits on top of the shared representation.

    Args:
        repr_dim:    Dimension of the shared representation (backbone output).
        num_classes: 1 → binary sigmoid output; >1 → softmax.
        name:        Keras model name.

    Returns:
        A tf.keras.Model that maps (batch, repr_dim) → (batch, num_classes).
    """
    inp = tf.keras.Input(shape=(repr_dim,), name=f"{name}_input")

    x = layers.Dense(32, activation="relu", name=f"{name}_fc1")(inp)
    x = layers.Dropout(0.2, name=f"{name}_drop")(x)

    if num_classes == 1:
        out = layers.Dense(1, activation="sigmoid", name=f"{name}_out")(x)
    else:
        out = layers.Dense(num_classes, activation="softmax", name=f"{name}_out")(x)

    return Model(inputs=inp, outputs=out, name=name)

# Full MTL Model

class MTLModel(tf.keras.Model):
    """
    Full Multi-Task Learning model.

    Forward pass:
        input  → backbone → shared_repr
                                ├── head_a → pred_a
                                └── head_b → pred_b

    Args:
        input_dim:    Number of raw input features.
        repr_dim:     Output dimension of the shared backbone.
        num_classes_a: Output size for Task A (1 = binary).
        num_classes_b: Output size for Task B (1 = binary).
    """

    def __init__(
        self,
        input_dim: int,
        repr_dim: int = 64,
        num_classes_a: int = 1,
        num_classes_b: int = 1,
    ):
        super().__init__(name="MTLModel")
        self.backbone = build_backbone(input_dim, name="shared_backbone")
        self.head_a = build_task_head(repr_dim, num_classes_a, name="head_a")
        self.head_b = build_task_head(repr_dim, num_classes_b, name="head_b")

    def call(self, inputs, training: bool = False):
        shared = self.backbone(inputs, training=training)
        pred_a = self.head_a(shared, training=training)
        pred_b = self.head_b(shared, training=training)
        return pred_a, pred_b

    def get_config(self):
        return {}
