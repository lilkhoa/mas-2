"""Convert AUTOTRAINER Keras HDF5 + training_config.pkl cases into mas2 TaskConfig specs."""

from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import h5py
import numpy as np
import yaml

DATASET_MAP = {
    "Blob": ("blobs", 700, 300),
    "Circle": ("circle", 700, 300),
    "MNIST": ("mnist", 60000, 10000),
    "CIFAR-10": ("cifar10", 50000, 10000),
}


def _find_layer_tensors(weights_group, layer_name: str) -> dict[str, np.ndarray]:
    found: dict[str, np.ndarray] = {}

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            leaf = name.split("/")[-1]
            if leaf.startswith("kernel"):
                found["kernel"] = np.asarray(obj, dtype=np.float32)
            elif leaf.startswith("bias"):
                found["bias"] = np.asarray(obj, dtype=np.float32)

    weights_group[layer_name].visititems(visitor)
    return found


def convert_case(
    case: dict,
    out_dir: Path,
    *,
    model_id: str = "Qwen/Qwen3.5-4B",
    device: str = "auto",
    budget_seconds: float = 900.0,
    fallback_raw_root: Path | None = None,
) -> dict:
    case_dir = Path(case["case_path"])
    if not (case_dir / "model.h5").exists() and fallback_raw_root is not None:
        case_dir = fallback_raw_root / Path(*case["case_id"].split("/"))
    h5_path = case_dir / "model.h5"
    cfg_path = case_dir / "training_config.pkl"

    with cfg_path.open("rb") as f:
        raw_cfg = pickle.load(f)

    with h5py.File(h5_path, "r") as hf:
        raw_mc = hf.attrs["model_config"]
        if isinstance(raw_mc, bytes):
            raw_mc = raw_mc.decode("utf-8")
        keras_layers = json.loads(raw_mc)["config"]["layers"]
        mw = hf["model_weights"]

        non_input = [l for l in keras_layers if l["class_name"] != "InputLayer"]
        last_idx = len(non_input) - 1
        spec_layers = []
        weights_out = {}

        for idx, layer in enumerate(non_input):
            cls = layer["class_name"]
            lcfg = layer["config"]
            lname = layer.get("name") or lcfg.get("name") or f"layer_{idx}"
            is_last = idx == last_idx

            if cls == "Dense":
                tensors = _find_layer_tensors(mw, lname)
                kernel = tensors["kernel"]
                in_f, out_f = int(kernel.shape[0]), int(kernel.shape[1])
                key = f"l{idx:02d}_{lname}"
                weights_out[f"{key}__weight"] = kernel.T.copy()
                if "bias" in tensors:
                    weights_out[f"{key}__bias"] = tensors["bias"].copy()
                act = lcfg.get("activation")
                if is_last and (act == "softmax" or (act == "sigmoid" and out_f == 1)):
                    act = None
                spec_layers.append({
                    "type": "Dense", "name": lname, "weight_key": key,
                    "in_features": in_f, "out_features": out_f,
                    "use_bias": bool(lcfg.get("use_bias", True)), "activation": act,
                })
            elif cls == "Conv2D":
                tensors = _find_layer_tensors(mw, lname)
                kernel = tensors["kernel"]
                kH, kW, in_c, out_c = (int(x) for x in kernel.shape)
                key = f"l{idx:02d}_{lname}"
                weights_out[f"{key}__weight"] = np.transpose(kernel, (3, 2, 0, 1)).copy()
                if "bias" in tensors:
                    weights_out[f"{key}__bias"] = tensors["bias"].copy()
                spec_layers.append({
                    "type": "Conv2D", "name": lname, "weight_key": key,
                    "in_channels": in_c, "out_channels": out_c,
                    "kernel_size": [kH, kW], "strides": list(lcfg.get("strides", [1, 1])),
                    "padding": 0, "use_bias": bool(lcfg.get("use_bias", True)),
                    "activation": lcfg.get("activation"),
                })
            elif cls in ("MaxPooling2D", "AveragePooling2D"):
                ps = list(lcfg.get("pool_size", [2, 2]))
                spec_layers.append({"type": cls, "name": lname, "pool_size": ps, "strides": list(lcfg.get("strides") or ps)})
            elif cls == "Flatten":
                spec_layers.append({"type": "Flatten", "name": lname})
            elif cls == "Dropout":
                spec_layers.append({"type": "Dropout", "name": lname, "rate": float(lcfg.get("rate", 0.0))})
            elif cls == "Activation":
                act = lcfg.get("activation")
                prev_out = next((l["out_features"] for l in reversed(spec_layers) if l["type"] == "Dense"), None)
                if is_last and (act == "softmax" or (act == "sigmoid" and prev_out == 1)):
                    continue
                spec_layers.append({"type": "Activation", "name": lname, "activation": act})
            else:
                raise ValueError(f"Unsupported layer {cls} in {case['case_id']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / "model_spec.json"
    weights_path = out_dir / "initial_weights.npz"
    task_path = out_dir / "task.yaml"

    ds_name, train_n, val_n = DATASET_MAP[case["dataset_dir"]]
    spec_path.write_text(json.dumps({"case_id": case["case_id"], "dataset": ds_name, "layers": spec_layers}, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(weights_path, **weights_out)

    opt = str(raw_cfg.get("optimizer", "sgd")).lower()
    opt_kwargs = raw_cfg.get("opt_kwargs") or {}
    lr = float(opt_kwargs.get("lr", opt_kwargs.get("learning_rate", 0.01)))
    if not np.isfinite(lr) or lr <= 0:
        lr = 0.01
    mom = float(opt_kwargs.get("momentum", 0.0)) if opt in ("sgd", "rmsprop") else 0.0
    mom = max(0.0, min(mom, 0.999))
    bs = int(raw_cfg.get("batch_size", 64))
    epochs = int(raw_cfg.get("epoch", 50))
    is_fast = ds_name in ("blobs", "circle")

    task = {
        "dataset": ds_name,
        "data_dir": "data",
        "device": device,
        "seed": 11,
        "train_samples": train_n,
        "val_samples": val_n,
        "observation_interval": 5,
        "window": 5,
        "model_id": model_id,
        "model_spec_path": str(spec_path.resolve()),
        "initial_weights_path": str(weights_path.resolve()),
        "training": {
            "optimizer": opt if opt in ("sgd", "adam", "adamw", "rmsprop") else "sgd",
            "learning_rate": lr,
            "momentum": mom,
            "batch_size": max(1, min(bs, 2048)),
            "epsilon": float(opt_kwargs.get("epsilon", 1e-7)),
        },
        "policy": {
            "max_epochs": epochs,
            "budget_seconds": budget_seconds,
            "max_trials": 1,
            "max_verification_epochs": 10,
            "promotion_window": 2,
            "min_gain": 0.005,
            "min_correct_gain": 3,
            "cooldown_rounds": 2,
            "intervention_cooldown_epochs": 5,
            "epoch_seconds_estimate": 0.5 if is_fast else 15.0,
            "worker_overhead_seconds": 1.0 if is_fast else 5.0,
            "safety_margin": 0.20,
            "use_llm_gray_zone": True,
        },
    }
    task_path.write_text(yaml.safe_dump(task, sort_keys=False), encoding="utf-8")
    return {
        "slug": out_dir.name,
        "case_id": case["case_id"],
        "dataset_dir": case["dataset_dir"],
        "primary_issue": case["primary_issue"],
        "origin_best_acc": case.get("origin_best_acc"),
        "autotrainer_test_acc": case.get("autotrainer_test_acc"),
        "task_yaml": str(task_path.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--budget-seconds", type=float, default=900.0)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fallback_raw = manifest_path.parent / "raw"
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    converted = []
    for idx, case in enumerate(manifest["cases"], 1):
        short_id = re.sub(r"[^a-zA-Z0-9]+", "", case["case_id"].split("-")[-1])[:12]
        slug = f"{idx:03d}_{case['dataset_dir']}_{case['primary_issue']}_{short_id}"
        converted.append(
            convert_case(
                case,
                out_root / slug,
                model_id=args.model,
                device=args.device,
                budget_seconds=args.budget_seconds,
                fallback_raw_root=fallback_raw if fallback_raw.exists() else None,
            )
        )

    suite_out = out_root / "suite_manifest.json"
    suite_out.write_text(json.dumps({"count": len(converted), "cases": converted}, indent=2) + "\n", encoding="utf-8")
    print(f"Converted {len(converted)}/{len(manifest['cases'])} cases -> {suite_out}")


if __name__ == "__main__":
    main()
