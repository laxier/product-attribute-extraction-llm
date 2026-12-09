"""Запуск обучения адаптера Gemma 4 E4B."""
from pathlib import Path

from qlora_training import train_qlora


def train(data_dir: Path, output_dir: Path) -> Path:
    return train_qlora("google/gemma-4-E4B-it", data_dir, output_dir)
