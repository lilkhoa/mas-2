#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GH_REPO="${GH_REPO:-}"
GH_TOKEN="${GH_TOKEN:-}"
RESULTS_BRANCH="${RESULTS_BRANCH:-mas2-results-rule}"
RUN_TAG="${RUN_TAG:-rule_100_900s}"
OUT_DIR="${OUT_DIR:-$ROOT/results/$RUN_TAG}"
DEVICE="${DEVICE:-auto}"
OBSERVATION_INTERVAL="${OBSERVATION_INTERVAL:-5}"

mkdir -p "$OUT_DIR/part1_50" "$OUT_DIR/part2_50"
LOG_FILE="$OUT_DIR/run.log"
exec > >(tee -a "$LOG_FILE") 2>&1

pip install -q h5py pydantic PyYAML filelock python-dotenv scikit-learn
pip install -q --no-deps -e "$ROOT"

# Pre-download MNIST & CIFAR-10 once before launching parallel workers
python -c "
from mas2.schemas import TaskConfig
from mas2.training.datasets import prepare_dataset
prepare_dataset(TaskConfig(dataset='mnist', train_samples=60000, val_samples=10000))
prepare_dataset(TaskConfig(dataset='cifar10', train_samples=50000, val_samples=10000))
print('Datasets prepared.')
"

python "$ROOT/scripts/import_autotrainer.py" \
  --manifest "$ROOT/benchmarks/autotrainer_50/selected_50.json" \
  --out-root "$ROOT/benchmarks/autotrainer_50/converted" \
  --device "$DEVICE"

python "$ROOT/scripts/import_autotrainer.py" \
  --manifest "$ROOT/benchmarks/autotrainer_next_50/selected_next_50.json" \
  --out-root "$ROOT/benchmarks/autotrainer_next_50/converted" \
  --device "$DEVICE"

push_results() {
  local label="$1"
  [[ -z "$GH_TOKEN" || -z "$GH_REPO" ]] && return 0
  local push_dir="/tmp/mas2_rule_push"
  local remote_url="https://x-access-token:${GH_TOKEN}@github.com/${GH_REPO}.git"
  rm -rf "$push_dir"
  mkdir -p "$push_dir"
  set +e
  if git ls-remote --exit-code --heads "$remote_url" "$RESULTS_BRANCH" >/dev/null 2>&1; then
    git clone --depth 1 --branch "$RESULTS_BRANCH" "$remote_url" "$push_dir" >/dev/null 2>&1
    cd "$push_dir"
  else
    cd "$push_dir"
    git init -q && git checkout -q -b "$RESULTS_BRANCH" && git remote add origin "$remote_url"
  fi
  git config user.name "mas2-rule-runner"
  git config user.email "mas2-runner@users.noreply.github.com"
  local target="$push_dir/results/$RUN_TAG"
  mkdir -p "$target"
  (
    cd "$OUT_DIR"
    find . -type f \( -name "run.log" -o -name "part*.log" -o -name "rule_progress.json" -o -name "rule_summary.json" -o -name "config.json" \) \
      -exec cp --parents {} "$target/" \;
  )
  git add "results/$RUN_TAG"
  if ! git diff --cached --quiet; then
    git commit -q -m "results(${RUN_TAG}): ${label}"
    git push -u origin "$RESULTS_BRANCH" >/dev/null 2>&1 && echo "[push] Synced ${label} -> ${RESULTS_BRANCH}"
  fi
  rm -rf "$push_dir"
  cd "$ROOT"
  set -e
}

# Run part 1 (50 cases) on GPU 0 and part 2 (50 cases) on GPU 1 in parallel!
echo "=== Starting 100-case Rule-Based (AUTOTRAINER 900s) on GPU 0 & GPU 1 in parallel ==="
CUDA_VISIBLE_DEVICES=0 python -u "$ROOT/scripts/run_rule_benchmark.py" \
  --suite "$ROOT/benchmarks/autotrainer_50/converted/suite_manifest.json" \
  --out-dir "$OUT_DIR/part1_50" \
  --device "$DEVICE" \
  --observation-interval "$OBSERVATION_INTERVAL" \
  --prune-checkpoints > "$OUT_DIR/part1.log" 2>&1 &
PID1=$!

CUDA_VISIBLE_DEVICES=1 python -u "$ROOT/scripts/run_rule_benchmark.py" \
  --suite "$ROOT/benchmarks/autotrainer_next_50/converted/suite_manifest.json" \
  --out-dir "$OUT_DIR/part2_50" \
  --device "$DEVICE" \
  --observation-interval "$OBSERVATION_INTERVAL" \
  --prune-checkpoints > "$OUT_DIR/part2.log" 2>&1 &
PID2=$!

# Periodically sync progress every 10 minutes while both workers run
while kill -0 "$PID1" 2>/dev/null || kill -0 "$PID2" 2>/dev/null; do
  sleep 600
  p1=$(python -c "import json,pathlib; p=pathlib.Path('$OUT_DIR/part1_50/rule_progress.json'); print(json.loads(p.read_text())['count'] if p.exists() else 0)")
  p2=$(python -c "import json,pathlib; p=pathlib.Path('$OUT_DIR/part2_50/rule_progress.json'); print(json.loads(p.read_text())['count'] if p.exists() else 0)")
  echo "[heartbeat] part1=${p1}/50, part2=${p2}/50"
  push_results "progress part1=${p1}/50 part2=${p2}/50"
done

wait "$PID1"
RC1=$?
wait "$PID2"
RC2=$?
echo "=== Finished: part1_rc=${RC1}, part2_rc=${RC2} ==="
push_results "final 100/100 (rc1=${RC1}, rc2=${RC2})"
exit $((RC1 | RC2))
