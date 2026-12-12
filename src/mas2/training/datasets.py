"""Deterministic dataset loaders for synthetic, blobs, circle, mnist, and cifar10."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Subset, TensorDataset

from mas2.schemas import TaskConfig


def _manifest_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def prepare_dataset(spec: TaskConfig) -> dict[str, Any]:
    """Ensure dataset is downloaded/prepared and return deterministic manifest metadata."""
    root = Path(spec.data_dir)
    root.mkdir(parents=True, exist_ok=True)
    if spec.dataset == "mnist":
        from torchvision.datasets import MNIST
        MNIST(str(root), train=True, download=True)
        if spec.train_samples == 60000 and spec.val_samples == 10000:
            MNIST(str(root), train=False, download=True)
    elif spec.dataset == "cifar10":
        from torchvision.datasets import CIFAR10
        CIFAR10(str(root), train=True, download=True)
        if spec.train_samples == 50000 and spec.val_samples == 10000:
            CIFAR10(str(root), train=False, download=True)

    meta = {
        "dataset": spec.dataset,
        "seed": spec.seed,
        "train_samples": spec.train_samples,
        "val_samples": spec.val_samples,
    }
    meta["version"] = _manifest_hash(meta)
    return meta


_DATASET_CACHE: dict[tuple[Any, ...], tuple[Dataset, Dataset]] = {}


def _as_mnist_tensor_dataset(raw: Any) -> TensorDataset:
    x = raw.data.float().unsqueeze(1) / 255.0
    y = raw.targets.long()
    return TensorDataset(x, y)


def _as_cifar10_tensor_dataset(raw: Any, normalize: bool = False) -> TensorDataset:
    x = torch.from_numpy(raw.data).permute(0, 3, 1, 2).float() / 255.0
    if normalize:
        x = (x - 0.5) / 0.5
    y = torch.tensor(raw.targets, dtype=torch.long)
    return TensorDataset(x, y)


def load_datasets(spec: TaskConfig) -> tuple[Dataset, Dataset, str]:
    """Load deterministic (train_dataset, val_dataset, dataset_version) matching AUTOTRAINER splits."""
    meta = {
        "dataset": spec.dataset,
        "seed": spec.seed,
        "train_samples": spec.train_samples,
        "val_samples": spec.val_samples,
    }
    version = _manifest_hash(meta)
    root = Path(spec.data_dir)
    cache_key = (str(root.resolve()), spec.dataset, spec.seed, spec.train_samples, spec.val_samples)
    if cache_key in _DATASET_CACHE:
        tr_ds, va_ds = _DATASET_CACHE[cache_key]
        return tr_ds, va_ds, version

    if spec.dataset == "blobs":
        from sklearn.datasets import make_blobs
        x, y = make_blobs(n_samples=1000, centers=3, n_features=2, cluster_std=2, random_state=2)
        x = ((x * 100) / 100).astype(np.float32)
        ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)))
        pair = (Subset(ds, list(range(spec.train_samples))), Subset(ds, list(range(700, 700 + spec.val_samples))))
        _DATASET_CACHE[cache_key] = pair
        return pair[0], pair[1], version

    if spec.dataset == "circle":
        from sklearn.datasets import make_circles
        x, y = make_circles(n_samples=1000, noise=0.1, random_state=1)
        x = ((x * 100) / 100).astype(np.float32)
        ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)))
        pair = (Subset(ds, list(range(spec.train_samples))), Subset(ds, list(range(700, 700 + spec.val_samples))))
        _DATASET_CACHE[cache_key] = pair
        return pair[0], pair[1], version

    if spec.dataset == "mnist":
        from torchvision import datasets
        if spec.train_samples == 60000 and spec.val_samples == 10000:
            tr = _as_mnist_tensor_dataset(datasets.MNIST(str(root), train=True, download=False))
            va = _as_mnist_tensor_dataset(datasets.MNIST(str(root), train=False, download=False))
            _DATASET_CACHE[cache_key] = (tr, va)
            return tr, va, version
        full = _as_mnist_tensor_dataset(datasets.MNIST(str(root), train=True, download=False))
        order = torch.randperm(len(full), generator=torch.Generator().manual_seed(spec.seed)).tolist()
        pair = (Subset(full, order[: spec.train_samples]), Subset(full, order[55000 : 55000 + spec.val_samples]))
        _DATASET_CACHE[cache_key] = pair
        return pair[0], pair[1], version

    if spec.dataset == "cifar10":
        from torchvision import datasets
        if spec.train_samples == 50000 and spec.val_samples == 10000:
            tr = _as_cifar10_tensor_dataset(datasets.CIFAR10(str(root), train=True, download=False), normalize=False)
            va = _as_cifar10_tensor_dataset(datasets.CIFAR10(str(root), train=False, download=False), normalize=False)
            _DATASET_CACHE[cache_key] = (tr, va)
            return tr, va, version
        full = _as_cifar10_tensor_dataset(datasets.CIFAR10(str(root), train=True, download=False), normalize=True)
        order = torch.randperm(len(full), generator=torch.Generator().manual_seed(spec.seed)).tolist()
        pair = (Subset(full, order[: spec.train_samples]), Subset(full, order[45000 : 45000 + spec.val_samples]))
        _DATASET_CACHE[cache_key] = pair
        return pair[0], pair[1], version

    # Synthetic fallback for fast CPU unit/smoke tests
    gen = torch.Generator().manual_seed(spec.seed)
    total = spec.train_samples + spec.val_samples
    x = torch.randn(total, 3, 16, 16, generator=gen)
    y = (x[:, 0].mean(dim=(1, 2)) > 0).long()
    ds = TensorDataset(x, y)
    return Subset(ds, list(range(spec.train_samples))), Subset(ds, list(range(spec.train_samples, total))), version
