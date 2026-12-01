"""Configuration for the AG News multi-kernel CNN experiments."""
from dataclasses import dataclass


@dataclass
class Config:
    seed: int = 42
    max_length: int = 64
    embedding_dim: int = 128
    filters: int = 128
    kernels: tuple = (3, 4, 5)
    dropout: float = 0.3
    batch_size: int = 128
    learning_rate: float = 1e-3
    epochs: int = 10
    patience: int = 3
    validation_fraction: float = 0.1
    noise_probability: float = 0.12
    noise_fraction: float = 0.5
    max_vocab: int = 50000
    min_frequency: int = 2
    num_workers: int = 0
    device: str = "auto"

