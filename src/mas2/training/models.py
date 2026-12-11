"""PyTorch model builders: AUTOTRAINER SequentialSpecModel + built-in SmallCNN."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mas2.schemas import TaskConfig, TrainingConfig


class Exponential(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.exp(x)


class KerasFlatten(nn.Module):
    """Flatten matching Keras channels_last ordering (N, C, H, W) -> (N, H*W*C)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x.permute(0, 2, 3, 1).contiguous()
        return x.flatten(1)


def _make_activation(name: str | None) -> nn.Module | None:
    if name in (None, "linear"):
        return None
    mapping = {
        "relu": nn.ReLU,
        "leaky_relu": lambda: nn.LeakyReLU(0.01),
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "elu": nn.ELU,
        "selu": nn.SELU,
        "softsign": nn.Softsign,
        "exponential": Exponential,
        "softmax": lambda: nn.Softmax(dim=1),
    }
    if name not in mapping:
        raise ValueError(f"Unsupported activation: {name}")
    return mapping[name]()


def _apply_weight_init(module: nn.Module, mode: str) -> None:
    if mode in (None, "keep"):
        return
    with torch.no_grad():
        for layer in module.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                if mode == "xavier":
                    nn.init.xavier_uniform_(layer.weight)
                elif mode == "kaiming":
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                elif mode == "lecun":
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="linear")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)


class SequentialSpecModel(nn.Module):
    """Builds a PyTorch Sequential model faithful to an AUTOTRAINER Keras model_spec.json + .npz."""

    def __init__(
        self,
        spec_path: str | Path,
        weights_path: str | Path | None = None,
        hidden_activation: str = "keep",
        use_batchnorm: bool = False,
        weight_init: str = "keep",
    ):
        super().__init__()
        self.spec_data = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        spec_layers = self.spec_data["layers"]
        param_indices = [i for i, e in enumerate(spec_layers) if e["type"] in ("Dense", "Conv2D")]
        last_param_idx = param_indices[-1] if param_indices else len(spec_layers) - 1

        modules: list[nn.Module] = []
        weight_layers: list[tuple[str, nn.Module]] = []
        for idx, entry in enumerate(spec_layers):
            kind = entry["type"]
            is_hidden = idx < last_param_idx
            if kind == "Dense":
                layer = nn.Linear(entry["in_features"], entry["out_features"], bias=entry.get("use_bias", True))
                modules.append(layer)
                weight_layers.append((entry["weight_key"], layer))
                if use_batchnorm and is_hidden:
                    modules.append(nn.BatchNorm1d(entry["out_features"]))
            elif kind == "Conv2D":
                layer = nn.Conv2d(
                    entry["in_channels"],
                    entry["out_channels"],
                    kernel_size=tuple(entry["kernel_size"]),
                    stride=tuple(entry.get("strides", [1, 1])),
                    padding=entry.get("padding", 0),
                    bias=entry.get("use_bias", True),
                )
                modules.append(layer)
                weight_layers.append((entry["weight_key"], layer))
                if use_batchnorm and is_hidden:
                    modules.append(nn.BatchNorm2d(entry["out_channels"]))
            elif kind == "MaxPooling2D":
                modules.append(nn.MaxPool2d(tuple(entry["pool_size"]), stride=tuple(entry.get("strides", entry["pool_size"]))))
            elif kind == "AveragePooling2D":
                modules.append(nn.AvgPool2d(tuple(entry["pool_size"]), stride=tuple(entry.get("strides", entry["pool_size"]))))
            elif kind == "Flatten":
                modules.append(KerasFlatten())
            elif kind == "Dropout":
                modules.append(nn.Dropout(p=float(entry.get("rate", 0.0))))
            elif kind == "Activation":
                act_name = entry.get("activation")
                if is_hidden and hidden_activation != "keep" and act_name not in (None, "linear"):
                    act_name = hidden_activation
                act = _make_activation(act_name)
                if act is not None:
                    modules.append(act)
            else:
                raise ValueError(f"Unsupported layer type: {kind}")

            if kind in ("Dense", "Conv2D"):
                act_name = entry.get("activation")
                if is_hidden and hidden_activation != "keep" and act_name not in (None, "linear"):
                    act_name = hidden_activation
                act = _make_activation(act_name)
                if act is not None:
                    modules.append(act)

        self.layers = nn.Sequential(*modules)
        if weight_init != "keep":
            _apply_weight_init(self, weight_init)
        elif weights_path:
            with np.load(weights_path, allow_pickle=False) as weights, torch.no_grad():
                for key, layer in weight_layers:
                    layer.weight.copy_(torch.from_numpy(weights[f"{key}__weight"]))
                    if layer.bias is not None and f"{key}__bias" in weights:
                        layer.bias.copy_(torch.from_numpy(weights[f"{key}__bias"]))

    def load_compatible_state(self, state_dict: dict[str, torch.Tensor]) -> None:
        try:
            self.load_state_dict(state_dict)
            return
        except RuntimeError:
            pass
        old_params = []
        seen = set()
        for key, tensor in state_dict.items():
            if key.endswith(".weight"):
                prefix = key[:-7]
                if prefix not in seen and tensor.ndim in (2, 4):
                    seen.add(prefix)
                    old_params.append((tensor, state_dict.get(f"{prefix}.bias")))
        new_layers = [m for m in self.layers if isinstance(m, (nn.Linear, nn.Conv2d))]
        with torch.no_grad():
            for layer, (w, b) in zip(new_layers, old_params):
                if layer.weight.shape == w.shape:
                    layer.weight.copy_(w)
                if layer.bias is not None and b is not None and layer.bias.shape == b.shape:
                    layer.bias.copy_(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SmallCNN(nn.Module):
    """Built-in CNN for synthetic / custom CIFAR-10 experiments."""

    def __init__(self, num_classes: int = 10, hidden_activation: str = "keep", use_batchnorm: bool = False, weight_init: str = "keep"):
        super().__init__()
        act_name = "relu" if hidden_activation == "keep" else hidden_activation
        layers: list[nn.Module] = []
        channels = 3
        for width in (32, 64, 128):
            layers.append(nn.Conv2d(channels, width, 3, padding=1))
            if use_batchnorm:
                layers.append(nn.BatchNorm2d(width))
            act = _make_activation(act_name)
            if act is not None:
                layers.append(act)
            layers.append(nn.MaxPool2d(2))
            channels = width
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Linear(128, num_classes)
        _apply_weight_init(self, weight_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x).flatten(1))


def create_model(spec: TaskConfig, cfg: TrainingConfig) -> nn.Module:
    if spec.model_spec_path:
        return SequentialSpecModel(
            spec.model_spec_path,
            weights_path=spec.initial_weights_path,
            hidden_activation=cfg.hidden_activation,
            use_batchnorm=cfg.use_batchnorm,
            weight_init=cfg.weight_init,
        )
    num_classes = 2 if spec.dataset == "synthetic" else 10
    return SmallCNN(
        num_classes=num_classes,
        hidden_activation=cfg.hidden_activation,
        use_batchnorm=cfg.use_batchnorm,
        weight_init=cfg.weight_init,
    )


def describe_model(spec: TaskConfig) -> str:
    if spec.model_spec_path and Path(spec.model_spec_path).is_file():
        data = json.loads(Path(spec.model_spec_path).read_text(encoding="utf-8"))
        layers = data.get("layers", [])
        kind = "CNN" if any(l["type"] == "Conv2D" for l in layers) else "MLP"
        acts = sorted({l.get("activation") for l in layers if l.get("activation") not in (None, "linear")})
        return f"{kind} ({len(layers)} layers, activations={acts})"
    return f"SmallCNN(dataset={spec.dataset})"
