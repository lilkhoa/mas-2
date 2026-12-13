#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-4B}"
API_KEY="${API_KEY:-my-secret-token}"
VLLM_GPU="${VLLM_GPU:-0}"
TRAIN_GPU="${TRAIN_GPU:-1}"
VLLM_PORT="${VLLM_PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MODE="${MODE:-both}"
RUN_TAG="${RUN_TAG:-mas2_batch3_50}"
SUITE_MANIFEST="${SUITE_MANIFEST:-benchmarks/autotrainer_batch3_50/selected_201_250.json}"
OUT_DIR="${OUT_DIR:-$ROOT/results/$RUN_TAG}"
OBSERVATION_INTERVAL="${OBSERVATION_INTERVAL:-5}"

mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/run.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "============================================================"
echo "[$(date '+%F %T')] MAS2 Server Runner — $RUN_TAG"
echo "  ROOT           : $ROOT"
echo "  MODEL_ID       : $MODEL_ID"
echo "  VLLM_GPU/PORT  : GPU $VLLM_GPU / :$VLLM_PORT (mem=$GPU_MEM_UTIL)"
echo "  TRAIN_GPU      : GPU $TRAIN_GPU"
echo "  SUITE_MANIFEST : $SUITE_MANIFEST"
echo "  OUT_DIR        : $OUT_DIR"
echo "============================================================"

# 1. Write .env pointing to local vLLM
cat <<EOF > "$ROOT/.env"
MAS2_LLM_BASE_URL=http://127.0.0.1:${VLLM_PORT}/v1
MAS2_LLM_API_KEY=${API_KEY}
MAS2_LLM_MODEL=${MODEL_ID}
MAS2_LLM_TIMEOUT_SECONDS=180
MAS2_LLM_MAX_OUTPUT_TOKENS=1024
MAS2_LLM_ENABLE_THINKING=false
EOF

# 2. Check if vLLM is already serving MODEL_ID; if not, start it in background
VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]]; then
    echo "[cleanup] Stopping vLLM (pid=$VLLM_PID)..."
    kill "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if curl -sf -H "Authorization: Bearer ${API_KEY}" "http://127.0.0.1:${VLLM_PORT}/v1/models" | grep -q "$MODEL_ID"; then
  echo "[vLLM] Already serving $MODEL_ID on :$VLLM_PORT — reusing."
else
  echo "[vLLM] Starting $MODEL_ID on GPU $VLLM_GPU (port $VLLM_PORT)..."
  CUDA_VISIBLE_DEVICES="$VLLM_GPU" python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_ID" \
    --served-model-name "$MODEL_ID" \
    --host 127.0.0.1 --port "$VLLM_PORT" \
    --dtype auto --max-model-len 8192 --max-num-seqs 4 \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --api-key "$API_KEY" \
    --default-chat-template-kwargs '{"enable_thinking":false}' \
    > "$OUT_DIR/vllm.log" 2>&1 &
  VLLM_PID=$!

  READY=0
  for _ in $(seq 1 180); do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "ERROR: vLLM exited early! Tail of $OUT_DIR/vllm.log:"
      tail -n 40 "$OUT_DIR/vllm.log"
      exit 1
    fi
    if curl -sf -H "Authorization: Bearer ${API_KEY}" "http://127.0.0.1:${VLLM_PORT}/v1/models" | grep -q "$MODEL_ID"; then
      READY=1
      break
    fi
    sleep 5
  done
  if [[ "$READY" -ne 1 ]]; then
    echo "ERROR: vLLM startup timed out."
    tail -n 40 "$OUT_DIR/vllm.log"
    exit 1
  fi
  echo "[vLLM] READY!"
fi

# 3. Convert suite manifest
CONVERTED_DIR="$(dirname "$ROOT/$SUITE_MANIFEST")/converted"
python "$ROOT/scripts/import_autotrainer.py" \
  --manifest "$ROOT/$SUITE_MANIFEST" \
  --out-root "$CONVERTED_DIR" \
  --model "$MODEL_ID" \
  --device cuda

# 4. Run all 50 cases (resume-safe) on TRAIN_GPU
echo "[bench] Running 50 cases on GPU $TRAIN_GPU..."
CUDA_VISIBLE_DEVICES="$TRAIN_GPU" python -u "$ROOT/scripts/run_benchmark.py" \
  --suite "$CONVERTED_DIR/suite_manifest.json" \
  --out-dir "$OUT_DIR" \
  --mode "$MODE" \
  --model "$MODEL_ID" \
  --device cuda \
  --observation-interval "$OBSERVATION_INTERVAL" \
  --prune-checkpoints

echo "[$(date '+%F %T')] DONE! Results saved to $OUT_DIR/benchmark_progress.json"
