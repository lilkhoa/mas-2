"""Resume-safe paired benchmark runner (PyTorch Baseline vs MAS2)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv

from mas2.llm import LLMGateway, LLMSettings
from mas2.orchestrator import run_experiment
from mas2.schemas import TaskConfig
from mas2.training.datasets import prepare_dataset
from mas2.training.worker import resolve_device, run_training_segment


def _prune_checkpoints(run_dir: Path, keep_path: str | None) -> None:
    keep = Path(keep_path).resolve() if keep_path else None
    for pt in run_dir.rglob("*.pt"):
        if keep is not None and pt.resolve() == keep:
            continue
        pt.unlink(missing_ok=True)


def _load_cached(spec: TaskConfig, summary_path: Path) -> dict | None:
    if not summary_path.is_file():
        return None
    cfg_path = summary_path.with_name("config.json")
    if cfg_path.is_file() and json.loads(cfg_path.read_text(encoding="utf-8")) == spec.model_dump(mode="json"):
        return json.loads(summary_path.read_text(encoding="utf-8"))
    return None


def run_baseline(spec: TaskConfig, out_dir: Path, prune: bool = False) -> dict:
    summary_path = out_dir / "baseline_summary.json"
    cached = _load_cached(spec, summary_path)
    if cached is not None:
        return cached
    out_dir.mkdir(parents=True, exist_ok=True)
    prepare_dataset(spec)
    started = time.monotonic()
    res = run_training_segment(spec, None, spec.policy.max_epochs, "baseline", out_dir, spec.policy.budget_seconds, training_config=spec.training)
    accs = [e.val_accuracy for e in res.events if e.val_accuracy is not None]
    losses = [e.val_loss for e in res.events if e.val_loss is not None]
    summary = {
        "mode": "baseline",
        "status": res.status,
        "epochs_completed": len(res.events),
        "best_accuracy": max(accs) if accs else None,
        "final_accuracy": accs[-1] if accs else None,
        "best_val_loss": min(losses) if losses else None,
        "seconds": round(time.monotonic() - started, 3),
        "best_checkpoint": res.best_checkpoint.path if res.best_checkpoint else None,
    }
    if prune:
        _prune_checkpoints(out_dir, summary["best_checkpoint"])
    (out_dir / "config.json").write_text(json.dumps(spec.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_mas(spec: TaskConfig, out_dir: Path, gateway: LLMGateway, prune: bool = False) -> dict:
    summary_path = out_dir / "mas_summary.json"
    cached = _load_cached(spec, summary_path)
    if cached is not None:
        return cached
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    resume = (out_dir / "state.json").is_file()
    state = run_experiment(spec, out_dir, resume=resume, gateway=gateway)
    summary = {
        "mode": "mas2",
        "status": state["status"],
        "reason": state.get("reason", ""),
        "epochs_completed": state["epoch"],
        "rounds": state["round"],
        "best_accuracy": state["best_accuracy"] if state["best_accuracy"] >= 0 else None,
        "worker_seconds": round(state["budget"]["consumed"], 3),
        "llm_seconds": round(state["llm_seconds"], 3),
        "wall_seconds": round(time.monotonic() - started, 3),
        "best_checkpoint": (state.get("best_checkpoint") or {}).get("path"),
    }
    if prune:
        _prune_checkpoints(out_dir, summary["best_checkpoint"])
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mode", choices=("baseline", "mas", "both"), default="both")
    parser.add_argument("--indices", default=None, help="Comma-separated 0-based indices")
    parser.add_argument("--model", default=None)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None)
    parser.add_argument("--budget-seconds", type=float, default=None)
    parser.add_argument("--observation-interval", type=int, default=None)
    parser.add_argument("--prune-checkpoints", action="store_true")
    args = parser.parse_args()

    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    if args.indices:
        idx_list = [int(x.strip()) for x in args.indices.split(",") if x.strip()]
        cases = [suite["cases"][i] for i in idx_list]
    else:
        cases = suite["cases"]

    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    gateway = LLMGateway(LLMSettings.from_env(args.model)) if args.mode in ("mas", "both") else None
    if gateway is not None:
        gateway.verify_ready()

    rows = []
    for i, case in enumerate(cases, 1):
        raw = yaml.safe_load(Path(case["task_yaml"]).read_text(encoding="utf-8"))
        if args.model:
            raw["model_id"] = args.model
        if args.device:
            raw["device"] = args.device
        if args.budget_seconds is not None:
            raw["policy"]["budget_seconds"] = args.budget_seconds
        if args.observation_interval is not None:
            raw["observation_interval"] = args.observation_interval
        spec = TaskConfig.model_validate(raw)
        spec.device = resolve_device(spec.device)

        case_dir = out_root / case["slug"]
        row = {
            "slug": case["slug"],
            "case_id": case["case_id"],
            "dataset": case["dataset_dir"],
            "primary_issue": case["primary_issue"],
            "origin_best_acc": case.get("origin_best_acc"),
            "autotrainer_test_acc": case.get("autotrainer_test_acc"),
            "max_epochs": spec.policy.max_epochs,
        }
        print(f"[{i}/{len(cases)}] {case['slug']} ({case['dataset_dir']}/{case['primary_issue']})", flush=True)
        if args.mode in ("baseline", "both"):
            row["baseline"] = run_baseline(spec, case_dir / "baseline", prune=args.prune_checkpoints)
            b = row["baseline"]
            print(f"  PT base : best={b['best_accuracy']} ep={b['epochs_completed']} status={b['status']} t={b['seconds']}s", flush=True)
        if args.mode in ("mas", "both"):
            assert gateway is not None
            row["mas"] = run_mas(spec, case_dir / "mas", gateway, prune=args.prune_checkpoints)
            m = row["mas"]
            print(f"  MAS2    : best={m['best_accuracy']} ep={m['epochs_completed']}/{spec.policy.max_epochs} r={m['rounds']} worker={m['worker_seconds']}s llm={m['llm_seconds']}s", flush=True)
        rows.append(row)
        (out_root / "benchmark_progress.json").write_text(
            json.dumps({"mode": args.mode, "count": len(rows), "rows": rows}, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
