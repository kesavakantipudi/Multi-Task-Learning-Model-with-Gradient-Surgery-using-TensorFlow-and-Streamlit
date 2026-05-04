from __future__ import annotations

from src.data import build_datasets
from src.training import train_baseline


def main() -> None:
    datasets = build_datasets()
    train_baseline(datasets.train, datasets.validation)


if __name__ == "__main__":
    main()
