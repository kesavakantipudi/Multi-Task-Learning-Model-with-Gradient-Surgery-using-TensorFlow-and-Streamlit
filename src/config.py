from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

FEATURE_DIM = 12
TRAIN_SAMPLES = 2400
VAL_SAMPLES = 600
TEST_SAMPLES = 600
TRAIN_BATCH_SIZE = 64
EPOCHS = 8
LEARNING_RATE = 1e-3
SEED = 42


@dataclass(frozen=True)
class ModelPaths:
    baseline_weights: Path = RESULTS_DIR / "baseline_model.weights.h5"
    pcgrad_weights: Path = RESULTS_DIR / "pcgrad_model.weights.h5"


PATHS = ModelPaths()
