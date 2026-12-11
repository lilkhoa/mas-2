"""CLI entrypoint for mas2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from dotenv import load_dotenv

from mas2.llm import LLMGateway, LLMSettings
from mas2.orchestrator import run_experiment
from mas2.schemas import TaskConfig


def load_task(path: str | Path) -> TaskConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return TaskConfig.model_validate(raw)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="mas2", description="Cost-Aware Multi-Agent ML Training Supervisor")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a single MAS experiment from a task YAML")
    p_run.add_argument("--config", required=True, help="Path to task YAML")
    p_run.add_argument("--out", required=True, help="Output directory")
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None)

    p_check = sub.add_parser("check-llm", help="Verify vLLM server readiness")
    p_check.add_argument("--model", default=None)

    args = parser.parse_args()
    if args.command == "check-llm":
        gw = LLMGateway(LLMSettings.from_env(args.model))
        gw.verify_ready()
        print(f"LLM READY: {gw.settings.model} @ {gw.settings.base_url}")
        return

    spec = load_task(args.config)
    if args.model:
        spec.model_id = args.model
    if args.device:
        spec.device = args.device
    gw = LLMGateway(LLMSettings.from_env(spec.model_id))
    gw.verify_ready()
    state = run_experiment(spec, args.out, resume=args.resume, gateway=gw)
    print(json.dumps({k: state[k] for k in ("status", "epoch", "round", "best_accuracy", "llm_seconds", "wall_seconds", "budget")}, indent=2))


if __name__ == "__main__":
    main()
