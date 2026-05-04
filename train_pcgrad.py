from __future__ import annotations

from src.config import RESULTS_DIR
from src.data import build_datasets
from src.training import train_pcgrad


def main() -> None:
    datasets = build_datasets()
    train_pcgrad(datasets.train, datasets.validation, RESULTS_DIR / "gradient_conflict.csv")


if __name__ == "__main__":
    main()
