"""Resume-safe runner for the fair PyTorch Rule-Based (AUTOTRAINER 900s) baseline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from mas2.rule_baseline import run_rule_baseline
from mas2.schemas import TaskConfig
from mas2.training.worker import resolve_device


def _prune_checkpoints(run_dir: Path) -> None:
    for pt in run_dir.rglob("*.pt"):
        pt.unlink(missing_ok=True)


def _load_cached(spec: TaskConfig, summary_path: Path) -> dict | None:
    if not summary_path.is_file():
        return None
    cfg_path = summary_path.with_name("config.json")
    if cfg_path.is_file() and json.loads(cfg_path.read_text(encoding="utf-8")) == spec.model_dump(mode="json"):
        return json.loads(summary_path.read_text(encoding="utf-8"))
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--indices", default=None)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--budget-seconds", type=float, default=None)
    parser.add_argument("--observation-interval", type=int, default=5)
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

    rows = []
    for i, case in enumerate(cases, 1):
        raw = yaml.safe_load(Path(case["task_yaml"]).read_text(encoding="utf-8"))
        raw["device"] = args.device
        if args.budget_seconds is not None:
            raw["policy"]["budget_seconds"] = args.budget_seconds
        if args.observation_interval is not None:
            raw["observation_interval"] = args.observation_interval
        spec = TaskConfig.model_validate(raw)
        spec.device = resolve_device(spec.device)

        case_dir = out_root / case["slug"] / "rule"
        summary_path = case_dir / "rule_summary.json"
        cached = _load_cached(spec, summary_path)
        if cached is not None:
            res = cached
        else:
            res = run_rule_baseline(spec, case_dir)
            if args.prune_checkpoints:
                _prune_checkpoints(case_dir)

        row = {
            "slug": case["slug"],
            "case_id": case["case_id"],
            "dataset": case["dataset_dir"],
            "primary_issue": case["primary_issue"],
            "origin_best_acc": case.get("origin_best_acc"),
            "autotrainer_test_acc": case.get("autotrainer_test_acc"),
            "max_epochs": spec.policy.max_epochs,
            "rule": res,
        }
        rows.append(row)
        print(
            f"[{i}/{len(cases)}] {case['slug']} ({case['dataset_dir']}/{case['primary_issue']}) "
            f"-> rule best={res['best_accuracy']} overall={res['overall_best_accuracy']} "
            f"ep={res['epochs_completed']}/{spec.policy.max_epochs} intv={res['interventions']} "
            f"w={res['worker_seconds']}s status={res['status']}",
            flush=True,
        )
        (out_root / "rule_progress.json").write_text(
            json.dumps({"mode": "rule_autotrainer_900s", "count": len(rows), "rows": rows}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
