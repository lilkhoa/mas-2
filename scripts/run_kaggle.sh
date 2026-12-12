#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-4B}"
API_KEY="${API_KEY:-my-secret-token}"
MODE="${MODE:-both}"
DEVICE="${DEVICE:-auto}"
SUITE_MANIFEST="${SUITE_MANIFEST:-benchmarks/autotrainer_50/selected_50.json}"
RUN_TAG="${RUN_TAG:-mas2_50_qwen4b}"
OUT_DIR="${OUT_DIR:-$ROOT/results/$RUN_TAG}"
GH_REPO="${GH_REPO:-}"
GH_TOKEN="${GH_TOKEN:-}"
RESULTS_BRANCH="${RESULTS_BRANCH:-mas2-results}"
CASE_INDICES="${CASE_INDICES:-}"
BUDGET_SECONDS="${BUDGET_SECONDS:-}"
OBSERVATION_INTERVAL="${OBSERVATION_INTERVAL:-5}"
TRAIN_CUDA_DEVICE="${TRAIN_CUDA_DEVICE:-}"

mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/run.log"
exec > >(tee -a "$LOG_FILE") 2>&1

push_results() {
  local label="$1"
  [[ -z "$GH_TOKEN" || -z "$GH_REPO" ]] && return 0
  local push_dir="/tmp/mas2_push"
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
  git config user.name "mas2-runner"
  git config user.email "mas2-runner@users.noreply.github.com"
  local target="$push_dir/results/$RUN_TAG"
  mkdir -p "$target"
  (
    cd "$OUT_DIR"
    find . -type f \( -name "run.log" -o -name "benchmark_progress.json" -o -name "*_summary.json" -o -name "state.json" -o -name "config.json" -o -name "events.jsonl" \) \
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

if [[ -n "$GH_TOKEN" && -n "$GH_REPO" ]]; then
  REMOTE_URL="https://x-access-token:${GH_TOKEN}@github.com/${GH_REPO}.git"
  if git ls-remote --exit-code --heads "$REMOTE_URL" "$RESULTS_BRANCH" >/dev/null 2>&1; then
    rm -rf /tmp/mas2_restore
    if git clone --depth 1 --branch "$RESULTS_BRANCH" "$REMOTE_URL" /tmp/mas2_restore >/dev/null 2>&1; then
      if [[ -d "/tmp/mas2_restore/results/$RUN_TAG" ]]; then
        cp -rn "/tmp/mas2_restore/results/$RUN_TAG/." "$OUT_DIR/" 2>/dev/null || cp -r "/tmp/mas2_restore/results/$RUN_TAG/." "$OUT_DIR/"
        echo "[restore] Restored previous results from GitHub ($RESULTS_BRANCH)."
      fi
    fi
    rm -rf /tmp/mas2_restore
  fi
fi

pip install -q h5py pydantic PyYAML httpx filelock python-dotenv scikit-learn
pip install -q --no-deps -e "$ROOT"

cat <<EOF > "$ROOT/.env"
MAS2_LLM_BASE_URL=http://127.0.0.1:8000/v1
MAS2_LLM_API_KEY=$API_KEY
MAS2_LLM_MODEL=$MODEL_ID
MAS2_LLM_TIMEOUT_SECONDS=180
MAS2_LLM_MAX_OUTPUT_TOKENS=1024
MAS2_LLM_ENABLE_THINKING=false
EOF

CONVERTED_DIR="$(dirname "$ROOT/$SUITE_MANIFEST")/converted"
python "$ROOT/scripts/import_autotrainer.py" \
  --manifest "$ROOT/$SUITE_MANIFEST" \
  --out-root "$CONVERTED_DIR" \
  --model "$MODEL_ID" \
  --device "$DEVICE"

TOTAL=$(python -c "import json; print(len(json.load(open('$CONVERTED_DIR/suite_manifest.json'))['cases']))")
if [[ -n "$CASE_INDICES" ]]; then
  IFS=',' read -ra TARGETS <<< "$CASE_INDICES"
else
  TARGETS=()
  for i in $(seq 0 $((TOTAL - 1))); do TARGETS+=("$i"); done
fi

CUMULATIVE=""
STEP=0
for idx in "${TARGETS[@]}"; do
  idx="${idx// /}"
  [[ -z "$idx" ]] && continue
  STEP=$((STEP + 1))
  CUMULATIVE="${CUMULATIVE:+${CUMULATIVE},}${idx}"
  TRAIN_ENV=()
  [[ -n "$TRAIN_CUDA_DEVICE" ]] && TRAIN_ENV=(env "CUDA_VISIBLE_DEVICES=$TRAIN_CUDA_DEVICE")
  EXTRA=(--observation-interval "$OBSERVATION_INTERVAL")
  [[ -n "$BUDGET_SECONDS" ]] && EXTRA+=(--budget-seconds "$BUDGET_SECONDS")
  "${TRAIN_ENV[@]}" python -u "$ROOT/scripts/run_benchmark.py" \
    --suite "$CONVERTED_DIR/suite_manifest.json" \
    --out-dir "$OUT_DIR" \
    --mode "$MODE" \
    --indices "$CUMULATIVE" \
    --model "$MODEL_ID" \
    --device "$DEVICE" \
    "${EXTRA[@]}" \
    --prune-checkpoints
  push_results "case idx=${idx} (${STEP}/${#TARGETS[@]})"
done
