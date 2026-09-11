"""Central configuration for the public TMUR implementation.

The paper uses one common training recipe and dataset-specific coefficients for
the load-balancing and diversity losses.  Keeping both here means that changing
``DATASET`` in an entry point is sufficient to reproduce another dataset run.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path(os.environ.get("TMUR_DATA_ROOT", PROJECT_ROOT / "dataset"))
DEFAULT_OUTPUT_ROOT = Path(
    os.environ.get("TMUR_OUTPUT_ROOT", PROJECT_ROOT / "results" / "release")
)

PAPER_SEEDS = (3407, 7, 601, 101, 503)


# Dataset names match data.py.  Beta and gamma are the final values reported in
# the supplementary material of the accepted paper.
DATASET_HYPERPARAMS: dict[str, dict[str, float]] = {
    "HandWritten": {"beta": 0.10, "gamma": 0.0},
    "Scene": {"beta": 0.0, "gamma": 0.20},
    "LandUse21": {"beta": 0.05, "gamma": 0.0001},
    "NUS": {"beta": 0.05, "gamma": 0.05},
    "Caltech1016": {"beta": 0.05, "gamma": 0.05},
    "PIE": {"beta": 0.02, "gamma": 0.02},
    "Webkb": {"beta": 0.05, "gamma": 0.01},
    "Caltech101": {"beta": 0.05, "gamma": 0.10},
    "UCI": {"beta": 0.05, "gamma": 0.10},
    "CUB": {"beta": 0.05, "gamma": 0.05},
    "Animal": {"beta": 0.01, "gamma": 0.02},
    "MSRCV1": {"beta": 0.05, "gamma": 0.01},
    "BBC": {"beta": 0.0, "gamma": 0.05},
    "Leaves100": {"beta": 0.01, "gamma": 0.002},
}

DATASET_ALIASES = {
    "handwritten": "HandWritten",
    "scene": "Scene",
    "landuse": "LandUse21",
    "landuse21": "LandUse21",
    "nus": "NUS",
    "caltech-6v": "Caltech1016",
    "caltech6v": "Caltech1016",
    "caltech1016": "Caltech1016",
    "pie": "PIE",
    "webkb": "Webkb",
    "caltech": "Caltech101",
    "caltech101": "Caltech101",
    "uci": "UCI",
    "cub": "CUB",
    "animal": "Animal",
    "msrcv1": "MSRCV1",
    "bbc": "BBC",
    "leaves": "Leaves100",
    "leaves100": "Leaves100",
}


def canonical_dataset_name(name: str) -> str:
    """Resolve a user-facing dataset name to the canonical release name."""

    canonical = DATASET_ALIASES.get(name.strip().lower())
    if canonical is None:
        choices = ", ".join(DATASET_HYPERPARAMS)
        raise ValueError(f"Unsupported dataset {name!r}. Available datasets: {choices}")
    return canonical


@dataclass(frozen=True)
class TMURConfig:
    """Complete training configuration for the paper's TMUR model."""

    dataset: str
    beta: float
    gamma: float
    data_root: Path = DEFAULT_DATA_ROOT
    output_root: Path = DEFAULT_OUTPUT_ROOT / "tmur"
    test_ratio: float = 0.2
    batch_size: int = 128
    num_workers: int = 0
    seeds: tuple[int, ...] = PAPER_SEEDS

    # Model
    unified_dim: int = 256
    expert_hidden_dim: int = 512
    router_hidden_dim: int = 256
    num_attention_heads: int = 4
    dropout: float = 0.1
    router_noise_std: float = 0.1

    # Objective
    alpha: float = 0.3
    edl_annealing_epochs: int = 50
    edl_kl_weight: float = 0.0

    # Optimization
    epochs: int = 300
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    warmup_epochs: int = 10
    router_temperature_start: float = 3.0
    router_temperature_end: float = 1.0
    router_temperature_anneal_ratio: float = 0.6
    early_stopping_patience: int = 40
    early_stopping_min_delta: float = 0.0


def get_tmur_config(dataset: str) -> TMURConfig:
    """Return the full paper configuration for ``dataset``."""

    name = canonical_dataset_name(dataset)
    coefficients = DATASET_HYPERPARAMS[name]
    return TMURConfig(dataset=name, **coefficients)


def config_to_dict(config: TMURConfig) -> dict[str, Any]:
    """Convert a dataclass config to a JSON-serializable dictionary."""

    payload = asdict(config)
    for key, value in payload.items():
        if isinstance(value, Path):
            payload[key] = str(value)
        elif isinstance(value, tuple):
            payload[key] = list(value)
    return payload
