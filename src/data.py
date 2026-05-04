from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import FEATURE_DIM, SEED, TEST_SAMPLES, TRAIN_BATCH_SIZE, TRAIN_SAMPLES, VAL_SAMPLES


@dataclass(frozen=True)
class DatasetBundle:
    train: tf.data.Dataset
    validation: tf.data.Dataset
    test: tf.data.Dataset
    test_arrays: tuple[np.ndarray, np.ndarray, np.ndarray]


def _generate_split(num_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(num_samples, FEATURE_DIM)).astype(np.float32)
    shared_signal = features[:, 0] * 1.2 + features[:, 1] * 0.8 - features[:, 2] * 0.4
    task_a_logits = shared_signal + 0.35 * features[:, 3] - 0.2 * features[:, 4] + rng.normal(scale=0.7, size=num_samples)
    task_b_logits = (-shared_signal) + 0.5 * features[:, 5] + 0.3 * features[:, 6] + rng.normal(scale=0.7, size=num_samples)
    task_a = (task_a_logits > 0).astype(np.float32)
    task_b = (task_b_logits > 0).astype(np.float32)
    return features, task_a, task_b


def _make_dataset(features: np.ndarray, task_a: np.ndarray, task_b: np.ndarray, *, training: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((features, (task_a, task_b)))
    if training:
        ds = ds.shuffle(buffer_size=min(len(features), 2048), seed=SEED, reshuffle_each_iteration=True)
    return ds.batch(TRAIN_BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_datasets() -> DatasetBundle:
    train_x, train_a, train_b = _generate_split(TRAIN_SAMPLES, SEED)
    val_x, val_a, val_b = _generate_split(VAL_SAMPLES, SEED + 1)
    test_x, test_a, test_b = _generate_split(TEST_SAMPLES, SEED + 2)
    return DatasetBundle(
        train=_make_dataset(train_x, train_a, train_b, training=True),
        validation=_make_dataset(val_x, val_a, val_b, training=False),
        test=_make_dataset(test_x, test_a, test_b, training=False),
        test_arrays=(test_x, test_a, test_b),
    )


def ensure_data_dir() -> None:
    Path("data").mkdir(exist_ok=True)
