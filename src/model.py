from __future__ import annotations

import tensorflow as tf

from .config import FEATURE_DIM


class SharedBackbone(tf.keras.Model):
    def __init__(self, name: str = "shared_backbone"):
        super().__init__(name=name)
        self.dense1 = tf.keras.layers.Dense(64, activation="relu")
        self.norm1 = tf.keras.layers.BatchNormalization()
        self.dense2 = tf.keras.layers.Dense(32, activation="relu")
        self.dropout = tf.keras.layers.Dropout(0.15)

    def call(self, inputs, training: bool = False):
        x = self.dense1(inputs)
        x = self.norm1(x, training=training)
        x = self.dense2(x)
        x = self.dropout(x, training=training)
        return x


class MultiTaskModel(tf.keras.Model):
    def __init__(self):
        super().__init__(name="multi_task_model")
        self.backbone = SharedBackbone()
        self.head_a = tf.keras.Sequential(
            [tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(1, activation="sigmoid")],
            name="task_a_head",
        )
        self.head_b = tf.keras.Sequential(
            [tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(1, activation="sigmoid")],
            name="task_b_head",
        )

    def call(self, inputs, training: bool = False):
        shared = self.backbone(inputs, training=training)
        task_a = self.head_a(shared, training=training)
        task_b = self.head_b(shared, training=training)
        return task_a, task_b, shared


def build_model() -> MultiTaskModel:
    model = MultiTaskModel()
    model(tf.zeros((1, FEATURE_DIM), dtype=tf.float32), training=False)
    return model
