from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import EPOCHS, LEARNING_RATE, PATHS, RESULTS_DIR, SEED
from .metrics import classification_metrics, write_json
from .model import build_model


def set_seed(seed: int = SEED) -> None:
    tf.keras.utils.set_random_seed(seed)
    np.random.seed(seed)


def _append_rows(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _evaluate(model: tf.keras.Model, dataset: tf.data.Dataset) -> dict[str, dict[str, float]]:
    task_a_probs = []
    task_b_probs = []
    task_a_true = []
    task_b_true = []
    task_a_loss = tf.keras.losses.BinaryCrossentropy()
    task_b_loss = tf.keras.losses.BinaryCrossentropy()
    total_a_loss = []
    total_b_loss = []

    for features, (labels_a, labels_b) in dataset:
        pred_a, pred_b, _ = model(features, training=False)
        task_a_probs.append(pred_a.numpy())
        task_b_probs.append(pred_b.numpy())
        task_a_true.append(labels_a.numpy())
        task_b_true.append(labels_b.numpy())
        total_a_loss.append(float(task_a_loss(labels_a, pred_a).numpy()))
        total_b_loss.append(float(task_b_loss(labels_b, pred_b).numpy()))

    task_a_probs_arr = np.concatenate(task_a_probs)
    task_b_probs_arr = np.concatenate(task_b_probs)
    task_a_true_arr = np.concatenate(task_a_true)
    task_b_true_arr = np.concatenate(task_b_true)
    metrics_a = classification_metrics(task_a_true_arr, task_a_probs_arr)
    metrics_b = classification_metrics(task_b_true_arr, task_b_probs_arr)
    return {
        "task_a": {**metrics_a, "loss": float(np.mean(total_a_loss))},
        "task_b": {**metrics_b, "loss": float(np.mean(total_b_loss))},
    }


def _export_final_metrics(payload: dict[str, dict[str, dict[str, float]]]) -> None:
    final_path = RESULTS_DIR / "final_metrics.json"
    combined = {}
    if final_path.exists():
        try:
            combined = json.loads(final_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            combined = {}
    combined.update(payload)
    write_json(final_path, combined)


def _flatten_and_pad(grads, template_vars):
    flat_parts = []
    for grad, var in zip(grads, template_vars):
        if grad is None:
            grad = tf.zeros_like(var)
        flat_parts.append(tf.reshape(grad, [-1]))
    return tf.concat(flat_parts, axis=0)


def _unflatten(flat_vector: tf.Tensor, template_vars):
    grads = []
    offset = 0
    for var in template_vars:
        size = int(tf.size(var).numpy())
        piece = flat_vector[offset : offset + size]
        grads.append(tf.reshape(piece, var.shape))
        offset += size
    return grads


def pcgrad_project(gradients_a, gradients_b, template_vars):
    flat_a = _flatten_and_pad(gradients_a, template_vars)
    flat_b = _flatten_and_pad(gradients_b, template_vars)
    norm_a = tf.maximum(tf.norm(flat_a), 1e-8)
    norm_b = tf.maximum(tf.norm(flat_b), 1e-8)
    cosine = tf.reduce_sum(flat_a * flat_b) / (norm_a * norm_b)
    cosine_value = float(cosine.numpy())
    if cosine_value < 0:
        flat_a = flat_a - tf.reduce_sum(flat_a * flat_b) / tf.maximum(tf.reduce_sum(flat_b * flat_b), 1e-8) * flat_b
        flat_b = flat_b - tf.reduce_sum(flat_b * flat_a) / tf.maximum(tf.reduce_sum(flat_a * flat_a), 1e-8) * flat_a
    return _unflatten(flat_a, template_vars), _unflatten(flat_b, template_vars), cosine_value


def train_baseline(train_ds, val_ds, *, epochs: int = EPOCHS):
    set_seed()
    model = build_model()
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    loss_fn = tf.keras.losses.BinaryCrossentropy()
    rows = []

    for epoch in range(1, epochs + 1):
        train_losses = []
        for features, (labels_a, labels_b) in train_ds:
            with tf.GradientTape() as tape:
                pred_a, pred_b, _ = model(features, training=True)
                loss_a = loss_fn(labels_a, pred_a)
                loss_b = loss_fn(labels_b, pred_b)
                total_loss = loss_a + loss_b
            grads = tape.gradient(total_loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            train_losses.append(float(total_loss.numpy()))

        metrics = _evaluate(model, val_ds)
        rows.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "task_a_accuracy": metrics["task_a"]["accuracy"],
                "task_a_f1_score": metrics["task_a"]["f1_score"],
                "task_b_accuracy": metrics["task_b"]["accuracy"],
                "task_b_f1_score": metrics["task_b"]["f1_score"],
                "task_a_loss": metrics["task_a"]["loss"],
                "task_b_loss": metrics["task_b"]["loss"],
            }
        )

    _append_rows(RESULTS_DIR / "baseline_metrics.csv", rows, list(rows[0].keys()))
    model.save_weights(PATHS.baseline_weights)
    final_metrics = {"baseline": _evaluate(model, val_ds)}
    _export_final_metrics(final_metrics)
    return model, final_metrics["baseline"]


def train_pcgrad(train_ds, val_ds, conflict_log_path: Path, *, epochs: int = EPOCHS):
    set_seed()
    model = build_model()
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    loss_fn = tf.keras.losses.BinaryCrossentropy()
    rows = []
    conflict_rows = []
    step = 0

    backbone_vars = model.backbone.trainable_variables
    head_a_vars = model.head_a.trainable_variables
    head_b_vars = model.head_b.trainable_variables

    for epoch in range(1, epochs + 1):
        train_losses = []
        for features, (labels_a, labels_b) in train_ds:
            step += 1
            with tf.GradientTape(persistent=True) as tape:
                pred_a, pred_b, _ = model(features, training=True)
                loss_a = loss_fn(labels_a, pred_a)
                loss_b = loss_fn(labels_b, pred_b)

            backbone_grad_a = tape.gradient(loss_a, backbone_vars)
            backbone_grad_b = tape.gradient(loss_b, backbone_vars)
            head_a_grads = tape.gradient(loss_a, head_a_vars)
            head_b_grads = tape.gradient(loss_b, head_b_vars)
            del tape

            projected_a, projected_b, cosine = pcgrad_project(backbone_grad_a, backbone_grad_b, backbone_vars)
            conflict_rows.append({"step": step, "cosine_similarity": cosine})

            combined_backbone = [ga + gb for ga, gb in zip(projected_a, projected_b)]
            all_vars = backbone_vars + head_a_vars + head_b_vars
            all_grads = combined_backbone + head_a_grads + head_b_grads
            optimizer.apply_gradients(zip(all_grads, all_vars))
            train_losses.append(float((loss_a + loss_b).numpy()))

        metrics = _evaluate(model, val_ds)
        rows.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "task_a_accuracy": metrics["task_a"]["accuracy"],
                "task_a_f1_score": metrics["task_a"]["f1_score"],
                "task_b_accuracy": metrics["task_b"]["accuracy"],
                "task_b_f1_score": metrics["task_b"]["f1_score"],
                "task_a_loss": metrics["task_a"]["loss"],
                "task_b_loss": metrics["task_b"]["loss"],
            }
        )

    _append_rows(RESULTS_DIR / "pcgrad_metrics.csv", rows, list(rows[0].keys()))
    _append_rows(conflict_log_path, conflict_rows, ["step", "cosine_similarity"])
    model.save_weights(PATHS.pcgrad_weights)
    final_metrics = {"pcgrad": _evaluate(model, val_ds)}
    _export_final_metrics(final_metrics)
    return model, final_metrics["pcgrad"]
