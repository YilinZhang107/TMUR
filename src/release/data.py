"""Dataset loading and leakage-free preprocessing for multi-view benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import scipy.io as sio
from scipy import sparse
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import MinMaxScaler
import torch
from torch.utils.data import Dataset

try:
    from .config import DATASET_HYPERPARAMS, canonical_dataset_name
except ImportError:  # Support ``python src/release/main.py``.
    from config import DATASET_HYPERPARAMS, canonical_dataset_name


ArrayDict = dict[int, np.ndarray]


def _dense_float32(array: object) -> np.ndarray:
    if sparse.issparse(array):
        array = array.toarray()
    return np.asarray(array, dtype=np.float32)


def _require_file(data_root: Path, *names: str) -> Path:
    for name in names:
        path = data_root / name
        if path.is_file():
            return path
    expected = " or ".join(str(data_root / name) for name in names)
    raise FileNotFoundError(f"Dataset file not found. Expected {expected}")


def _mat_views(cell_array: np.ndarray, transpose: bool = False) -> ArrayDict:
    views: ArrayDict = {}
    for index, item in enumerate(cell_array.reshape(-1)):
        view = _dense_float32(item)
        views[index] = view.T if transpose else view
    return views


def _labels_from(data: dict[str, object], *keys: str) -> np.ndarray:
    for key in keys:
        if key in data:
            return np.asarray(data[key]).reshape(-1)
    raise KeyError(f"None of the label keys {keys} was found in the MAT file")


class MultiViewDataset(Dataset):
    """A torch dataset whose feature item is a dictionary of aligned views."""

    def __init__(
        self,
        name: str,
        views: ArrayDict,
        labels: np.ndarray,
        num_classes: int | None = None,
    ) -> None:
        if not views:
            raise ValueError("At least one view is required")

        ordered = sorted(views)
        if ordered != list(range(len(ordered))):
            views = {new_key: views[old_key] for new_key, old_key in enumerate(ordered)}

        self.name = name
        self.views = {key: _dense_float32(value) for key, value in views.items()}
        raw_labels = np.asarray(labels).reshape(-1)
        _, encoded_labels = np.unique(raw_labels, return_inverse=True)
        self.labels = encoded_labels.astype(np.int64)

        sample_counts = {view.shape[0] for view in self.views.values()}
        if len(sample_counts) != 1 or next(iter(sample_counts)) != self.labels.shape[0]:
            shapes = {key: value.shape for key, value in self.views.items()}
            raise ValueError(
                f"Views and labels are not sample-aligned: views={shapes}, labels={self.labels.shape}"
            )

        self.input_dims = [self.views[key].shape[1] for key in sorted(self.views)]
        self.num_views = len(self.views)
        self.num_classes = int(num_classes or np.unique(self.labels).size)

    def __len__(self) -> int:
        return self.labels.shape[0]

    def __getitem__(self, index: int) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
        views = {
            key: torch.from_numpy(value[index]) for key, value in self.views.items()
        }
        return views, torch.tensor(self.labels[index], dtype=torch.long)


def stratified_split_indices(
    labels: np.ndarray,
    seed: int,
    test_ratio: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Create the paper's deterministic 80/20 stratified split."""

    labels = np.asarray(labels, dtype=np.int64)
    indices = np.arange(labels.shape[0])
    try:
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=test_ratio, random_state=seed
        )
        train_index, test_index = next(splitter.split(indices[:, None], labels))
        return indices[train_index], indices[test_index]
    except ValueError:
        # Very small classes cannot always be stratified.  Preserve deterministic
        # behavior and make the fallback explicit instead of silently failing.
        generator = np.random.default_rng(seed)
        shuffled = generator.permutation(indices)
        test_size = max(1, int(round(labels.shape[0] * test_ratio)))
        return shuffled[test_size:], shuffled[:test_size]


def split_and_scale_dataset(
    dataset: MultiViewDataset,
    seed: int,
    test_ratio: float = 0.2,
) -> tuple[MultiViewDataset, MultiViewDataset, dict[str, object]]:
    """Split first, then fit one MinMax scaler per view on training data only."""

    train_index, test_index = stratified_split_indices(dataset.labels, seed, test_ratio)
    train_views: ArrayDict = {}
    test_views: ArrayDict = {}
    scalers: dict[int, MinMaxScaler] = {}

    for key, view in dataset.views.items():
        scaler = MinMaxScaler()
        train_views[key] = scaler.fit_transform(view[train_index]).astype(np.float32)
        test_views[key] = scaler.transform(view[test_index]).astype(np.float32)
        scalers[key] = scaler

    train_set = MultiViewDataset(
        dataset.name,
        train_views,
        dataset.labels[train_index],
        num_classes=dataset.num_classes,
    )
    test_set = MultiViewDataset(
        dataset.name,
        test_views,
        dataset.labels[test_index],
        num_classes=dataset.num_classes,
    )
    metadata = {
        "train_indices": train_index,
        "test_indices": test_index,
        "scalers": scalers,
    }
    return train_set, test_set, metadata


def _load_handwritten(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "Handwritten.mat"))
    return _mat_views(data["X"]), _labels_from(data, "Y")


def _load_scene(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "Scene15.mat"))
    return _mat_views(data["X"], transpose=True), _labels_from(data, "gt")


def _load_landuse(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "LandUse-21.mat"))
    return _mat_views(data["X"]), _labels_from(data, "Y")


def _load_nus(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "NUSWIDEOBJ.mat"))
    return _mat_views(data["X"]), _labels_from(data, "Y")


def _load_caltech6(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "Caltech101-20.mat"))
    return _mat_views(data["X"]), _labels_from(data, "Y")


def _load_pie(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "PIE.mat", "PIE_face_10.mat"))
    return _mat_views(data["X"], transpose=True), _labels_from(data, "gt")


def _load_webkb(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "webkb.mat"))
    return _mat_views(data["X"]), _labels_from(data, "Y")


def _load_caltech(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "2view-caltech101-8677sample.mat"))
    views = {
        key: value[:2908]
        for key, value in _mat_views(data["X"], transpose=True).items()
    }
    return views, _labels_from(data, "gt")[:2908]


def _load_uci(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "uci.mat"))
    views = {
        index: np.concatenate(
            [
                _dense_float32(data[f"x{index + 1}_train"]),
                _dense_float32(data[f"x{index + 1}_test"]),
            ]
        )
        for index in range(3)
    }
    labels = np.concatenate(
        [_labels_from(data, "gt_train"), _labels_from(data, "gt_test")]
    )
    return views, labels


def _load_cub(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "CUB.mat"))
    views = {
        0: np.concatenate(
            [_dense_float32(data["x1_train"]), _dense_float32(data["x1_test"])]
        ),
        1: np.concatenate(
            [_dense_float32(data["x2_train"]), _dense_float32(data["x2_test"])]
        ),
    }
    labels = np.concatenate(
        [_labels_from(data, "gt_train"), _labels_from(data, "gt_test")]
    )
    return views, labels


def _load_animal(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "Animal.mat", "animal.mat"))
    labels = _labels_from(data, "gt", "Y", "y")
    views = _mat_views(data["X"])
    for key, view in views.items():
        if view.shape[0] != labels.shape[0] and view.shape[1] == labels.shape[0]:
            views[key] = view.T
    return views, labels


def _load_msrcv1(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "MSRCV1_6views.mat"))
    views = {index: _dense_float32(data[f"x{index + 1}"]) for index in range(6)}
    return views, _labels_from(data, "gt")


def _load_bbc(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "BBC.mat", "BBC4view_685.mat"))
    views = {index: _dense_float32(data[f"x{index + 1}"]).T for index in range(4)}
    labels = (
        np.asarray(data["truelabel"][0][0]).reshape(-1)
        if "truelabel" in data
        else _labels_from(data, "Y", "gt")
    )
    return views, labels


def _load_leaves(root: Path) -> tuple[ArrayDict, np.ndarray]:
    data = sio.loadmat(_require_file(root, "100Leaves.mat"))
    return _mat_views(data["X"]), _labels_from(data, "Y")


LOADERS: dict[str, Callable[[Path], tuple[ArrayDict, np.ndarray]]] = {
    "HandWritten": _load_handwritten,
    "Scene": _load_scene,
    "LandUse21": _load_landuse,
    "NUS": _load_nus,
    "Caltech1016": _load_caltech6,
    "PIE": _load_pie,
    "Webkb": _load_webkb,
    "Caltech101": _load_caltech,
    "UCI": _load_uci,
    "CUB": _load_cub,
    "Animal": _load_animal,
    "MSRCV1": _load_msrcv1,
    "BBC": _load_bbc,
    "Leaves100": _load_leaves,
}


def available_datasets() -> tuple[str, ...]:
    return tuple(DATASET_HYPERPARAMS)


def load_dataset(name: str, data_root: str | Path) -> MultiViewDataset:
    """Load one of the fourteen datasets used in the paper."""

    canonical_name = canonical_dataset_name(name)
    views, labels = LOADERS[canonical_name](Path(data_root).expanduser())
    return MultiViewDataset(canonical_name, views, labels)


def make_synthetic_dataset(
    seed: int = 0,
    num_samples: int = 128,
    input_dims: tuple[int, ...] = (12, 16, 20),
    num_classes: int = 4,
) -> MultiViewDataset:
    """Create a small aligned dataset for installation and smoke tests."""

    generator = np.random.default_rng(seed)
    latent_dim = 8
    labels = generator.integers(0, num_classes, size=num_samples)
    centers = generator.normal(size=(num_classes, latent_dim))
    latent = centers[labels] + 0.3 * generator.normal(size=(num_samples, latent_dim))
    views = {}
    for index, input_dim in enumerate(input_dims):
        projection = generator.normal(size=(latent_dim, input_dim))
        noise = (0.05 + index * 0.03) * generator.normal(size=(num_samples, input_dim))
        views[index] = (latent @ projection + noise).astype(np.float32)
    return MultiViewDataset("SyntheticMV", views, labels, num_classes=num_classes)
