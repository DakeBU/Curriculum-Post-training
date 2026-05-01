#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

ENV_ACTIVATE="${ENV_ACTIVATE:-${CONDA_PREFIX:-$HOME/miniconda3/envs/curriculum}/bin/activate}"
if [[ ! -f "$ENV_ACTIVATE" ]]; then
  echo "ERROR: ENV_ACTIVATE not found: $ENV_ACTIVATE" >&2
  exit 1
fi

LOG_FILE="${LOG_FILE:-$PROJECT_ROOT/e2h_screen.log}"
mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

GPU_IDS_STR="${GPU_IDS_STR:-1,2,3,4,5,6,7}"
MIN_FREE_MIB="${MIN_FREE_MIB:-78000}"
CHECK_INTERVAL_SEC="${CHECK_INTERVAL_SEC:-60}"

MODEL_KEY="${MODEL_KEY:-qwen1.5b}" # qwen1.5b|qwen3b|llama3b
TASK_KEY="${TASK_KEY:-countdown}"
CURRICULUM_SCHEDULE="${CURRICULUM_SCHEDULE:-cosine}" # cosine|gaussian|balanced|classic
EXTRA_TRAIN_OVERRIDES="${EXTRA_TRAIN_OVERRIDES:-}"
EXTRA_TEST_OVERRIDES="${EXTRA_TEST_OVERRIDES:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
RUN_FINAL_TEST="${RUN_FINAL_TEST:-true}"

VLLM_API_PORT="${VLLM_PORT:-8000}"
# vLLM listens on VLLM_BIND_HOST, but training should connect via VLLM_CLIENT_HOST.
VLLM_BIND_HOST="${VLLM_BIND_HOST:-0.0.0.0}"
VLLM_CLIENT_HOST="${VLLM_CLIENT_HOST:-127.0.0.1}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-4096}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.5}"
VLLM_HEALTH_MAX_WAIT_SEC="${VLLM_HEALTH_MAX_WAIT_SEC:-900}"
VLLM_HEALTH_POLL_SEC="${VLLM_HEALTH_POLL_SEC:-2}"
VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-false}"
# Avoid leaking VLLM_PORT env var into vLLM internals: vLLM reads envs.VLLM_PORT
# for internal ephemeral port allocation and can spam "Port ... is already in use".
unset VLLM_PORT 2>/dev/null || true

# Derive vLLM/training GPU splits from GPU_IDS_STR unless explicitly overridden.
IFS=',' read -r -a ALL_GPU_IDS <<<"$GPU_IDS_STR"
if [[ "${#ALL_GPU_IDS[@]}" -lt 2 ]]; then
  echo "ERROR: GPU_IDS_STR must include >= 2 GPUs (1 for vLLM + >=1 for training)." >&2
  exit 1
fi

if [[ -z "${VLLM_GPU_ID:-}" ]]; then
  VLLM_GPU_ID="${ALL_GPU_IDS[0]}"
fi

if [[ -z "${TRAIN_GPU_IDS_STR:-}" ]]; then
  TRAIN_GPU_IDS_STR="$(IFS=','; echo "${ALL_GPU_IDS[*]:1}")"
fi

IFS=',' read -r -a TRAIN_GPU_IDS <<<"$TRAIN_GPU_IDS_STR"
if [[ "${#TRAIN_GPU_IDS[@]}" -lt 1 ]]; then
  echo "ERROR: TRAIN_GPU_IDS_STR is empty after reserving VLLM_GPU_ID=$VLLM_GPU_ID." >&2
  exit 1
fi

if [[ -z "${TRAIN_NUM_PROCESSES:-}" ]]; then
  TRAIN_NUM_PROCESSES="${#TRAIN_GPU_IDS[@]}"
fi

EXTRA_TRAIN_OVERRIDES_ARR=()
if [[ -n "$EXTRA_TRAIN_OVERRIDES" ]]; then
  read -r -a EXTRA_TRAIN_OVERRIDES_ARR <<<"$EXTRA_TRAIN_OVERRIDES"
fi

EXTRA_TEST_OVERRIDES_ARR=()
if [[ -n "$EXTRA_TEST_OVERRIDES" ]]; then
  read -r -a EXTRA_TEST_OVERRIDES_ARR <<<"$EXTRA_TEST_OVERRIDES"
fi

OUTPUT_DIR_OVERRIDES=()
if [[ -n "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR_OVERRIDES=("algorithm.args.output_dir=${OUTPUT_DIR}")
fi

# Training batch/split-batches compatibility
# HF Accelerate requires: if split_batches=true, batch_size % num_processes == 0.
TRAIN_PER_DEVICE_BATCH_SIZE="${TRAIN_PER_DEVICE_BATCH_SIZE:-16}"
ACCELERATE_SPLIT_BATCHES_DEFAULT="${ACCELERATE_SPLIT_BATCHES_DEFAULT:-true}"
AUTO_FIX_SPLIT_BATCHES="${AUTO_FIX_SPLIT_BATCHES:-true}"

SPLIT_BATCHES_OVERRIDES=()
if [[ "$ACCELERATE_SPLIT_BATCHES_DEFAULT" == "true" ]]; then
  if (( TRAIN_PER_DEVICE_BATCH_SIZE % TRAIN_NUM_PROCESSES != 0 )); then
    if [[ "$AUTO_FIX_SPLIT_BATCHES" == "true" ]]; then
      echo "[$(date '+%F %T')] NOTE: split_batches=true requires batch_size % num_processes == 0; got batch_size=${TRAIN_PER_DEVICE_BATCH_SIZE}, num_processes=${TRAIN_NUM_PROCESSES}. Disabling split_batches."
      SPLIT_BATCHES_OVERRIDES=("algorithm.args.accelerator_config.split_batches=false")
    else
      echo "ERROR: split_batches=true requires batch_size % num_processes == 0; got batch_size=${TRAIN_PER_DEVICE_BATCH_SIZE}, num_processes=${TRAIN_NUM_PROCESSES}." >&2
      echo "Set TRAIN_PER_DEVICE_BATCH_SIZE to a multiple of TRAIN_NUM_PROCESSES, or set AUTO_FIX_SPLIT_BATCHES=true." >&2
      exit 1
    fi
  fi
fi

case "$MODEL_KEY" in
  qwen1.5b) HF_MODEL="${HF_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" ;;
  qwen3b) HF_MODEL="${HF_MODEL:-Qwen/Qwen2.5-3B-Instruct}" ;;
  llama3b) HF_MODEL="${HF_MODEL:-meta-llama/Llama-3.2-3B-Instruct}" ;;
  *) echo "ERROR: unknown MODEL_KEY=$MODEL_KEY (expected qwen1.5b|qwen3b|llama3b)" >&2; exit 1 ;;
esac

HF_PREFETCH_MODEL="${HF_PREFETCH_MODEL:-true}"
HF_PREFETCH_RETRIES="${HF_PREFETCH_RETRIES:-5}"
HF_PREFETCH_WAIT_SEC="${HF_PREFETCH_WAIT_SEC:-20}"
MODEL_CACHE_DIR="${MODEL_CACHE_DIR:-$PROJECT_ROOT/.hf_cache}"
RUN_NAME="${RUN_NAME:-${MODEL_KEY}_${TASK_KEY}_e2h_${CURRICULUM_SCHEDULE}}"
WANDB_GROUP_NAME="${WANDB_GROUP_NAME:-${MODEL_KEY}_${TASK_KEY}_curriculum_compare}"

pick_eval_tp_size() {
  local model_key="$1"
  local num_gpus="$2"
  local candidates=()
  case "$model_key" in
    # Qwen2.5-1.5B also needs vocab-parallel divisibility in vLLM; TP=3 breaks.
    qwen1.5b) candidates=(6 4 2 1) ;;
    qwen3b) candidates=(8 4 2 1) ;;
    llama3b) candidates=(8 4 2 1) ;;
    *) candidates=(1) ;;
  esac
  for candidate in "${candidates[@]}"; do
    if (( candidate <= num_gpus )); then
      echo "$candidate"
      return
    fi
  done
  echo "1"
}

if [[ -z "${EVAL_TP_SIZE:-}" ]]; then
  EVAL_TP_SIZE="$(pick_eval_tp_size "$MODEL_KEY" "${#ALL_GPU_IDS[@]}")"
fi
if (( EVAL_TP_SIZE < 1 || EVAL_TP_SIZE > ${#ALL_GPU_IDS[@]} )); then
  echo "ERROR: Invalid EVAL_TP_SIZE=$EVAL_TP_SIZE for ${#ALL_GPU_IDS[@]} visible GPUs." >&2
  exit 1
fi
EVAL_GPU_IDS_STR="$(IFS=','; echo "${ALL_GPU_IDS[*]:0:EVAL_TP_SIZE}")"

echo "[$(date '+%F %T')] E2H runner starting"
echo "PROJECT_ROOT=$PROJECT_ROOT"
echo "LOG_FILE=$LOG_FILE"
echo "ENV_ACTIVATE=$ENV_ACTIVATE"
echo "GPU_IDS_STR=$GPU_IDS_STR"
echo "MIN_FREE_MIB=$MIN_FREE_MIB"
echo "MODEL_KEY=$MODEL_KEY (HF_MODEL=$HF_MODEL)"
echo "TASK_KEY=$TASK_KEY"
echo "CURRICULUM_SCHEDULE=$CURRICULUM_SCHEDULE"
echo "OUTPUT_DIR=${OUTPUT_DIR:-<default>}"
echo "EXTRA_TRAIN_OVERRIDES=$EXTRA_TRAIN_OVERRIDES"
echo "RUN_FINAL_TEST=$RUN_FINAL_TEST"
echo "EXTRA_TEST_OVERRIDES=$EXTRA_TEST_OVERRIDES"
echo "VLLM_GPU_ID=$VLLM_GPU_ID (BIND_HOST=$VLLM_BIND_HOST CLIENT_HOST=$VLLM_CLIENT_HOST PORT=$VLLM_API_PORT)"
echo "VLLM_HEALTH_MAX_WAIT_SEC=$VLLM_HEALTH_MAX_WAIT_SEC VLLM_HEALTH_POLL_SEC=$VLLM_HEALTH_POLL_SEC VLLM_ENFORCE_EAGER=$VLLM_ENFORCE_EAGER"
echo "TRAIN_GPU_IDS_STR=$TRAIN_GPU_IDS_STR (TRAIN_NUM_PROCESSES=$TRAIN_NUM_PROCESSES)"
echo "EVAL_GPU_IDS_STR=$EVAL_GPU_IDS_STR (EVAL_TP_SIZE=$EVAL_TP_SIZE)"
echo "VLLM_GPU_MEMORY_UTILIZATION=$VLLM_GPU_MEMORY_UTILIZATION"
echo "TRAIN_PER_DEVICE_BATCH_SIZE=$TRAIN_PER_DEVICE_BATCH_SIZE"
echo "HF_PREFETCH_MODEL=$HF_PREFETCH_MODEL (RETRIES=$HF_PREFETCH_RETRIES WAIT_SEC=$HF_PREFETCH_WAIT_SEC)"
echo "MODEL_CACHE_DIR=$MODEL_CACHE_DIR"
echo "RUN_NAME=$RUN_NAME"
echo "WANDB_GROUP_NAME=$WANDB_GROUP_NAME"

source "$ENV_ACTIVATE"

export HF_HOME="${HF_HOME:-$MODEL_CACHE_DIR}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-300}"

python - <<'PY'
import importlib.util as u
missing = [m for m in ("trl", "vllm", "peft", "tensorboard", "huggingface_hub") if u.find_spec(m) is None]
if missing:
    raise SystemExit(f"Missing Python deps in the active env: {missing}. Please install them before running.")
print("Dependency check OK: trl/vllm/peft/tensorboard/huggingface_hub")
PY

MODEL_PATH="$HF_MODEL"
if [[ "$HF_PREFETCH_MODEL" == "true" ]]; then
  echo "[$(date '+%F %T')] Prefetching model to local cache to avoid HF timeout..."
  mkdir -p "$MODEL_CACHE_DIR"
  export HF_MODEL MODEL_CACHE_DIR HF_PREFETCH_RETRIES HF_PREFETCH_WAIT_SEC
  MODEL_PATH="$(python - <<'PY'
import os
import time
import sys
from huggingface_hub import snapshot_download

repo_id = os.environ["HF_MODEL"]
cache_dir = os.environ["MODEL_CACHE_DIR"]
retries = int(os.environ["HF_PREFETCH_RETRIES"])
wait_sec = int(os.environ["HF_PREFETCH_WAIT_SEC"])
last_err = None
for attempt in range(1, retries + 1):
    try:
        path = snapshot_download(
            repo_id=repo_id,
            cache_dir=cache_dir,
            resume_download=True,
        )
        print(path)
        raise SystemExit(0)
    except Exception as err:
        last_err = err
        if attempt < retries:
            print(f"prefetch attempt {attempt}/{retries} failed: {err}", file=sys.stderr, flush=True)
            time.sleep(wait_sec)
if last_err is not None:
    raise last_err
PY
)"
  echo "[$(date '+%F %T')] Model cached at: $MODEL_PATH"
fi

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "[$(date '+%F %T')] NOTE: WANDB_API_KEY is not set; will log to tensorboard only."
  WANDB_OVERRIDES=()
else
  echo "[$(date '+%F %T')] WANDB_API_KEY is set; enabling wandb logging."
  export WANDB_API_KEY
  export WANDB_MODE="${WANDB_MODE:-online}"
  export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-$WANDB_GROUP_NAME}"
  export WANDB_NAME="${WANDB_NAME:-$RUN_NAME}"
  WANDB_OVERRIDES=("algorithm.args.report_to=[tensorboard,wandb]")
fi

wait_for_gpus() {
  local ids_csv="$1"
  local min_free="$2"
  local ok=0

  while [[ "$ok" -eq 0 ]]; do
    ok=1
    IFS=',' read -r -a ids <<<"$ids_csv"
    for id in "${ids[@]}"; do
      local free
      free="$(nvidia-smi --id="$id" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
      if [[ -z "$free" || "$free" -lt "$min_free" ]]; then
        ok=0
      fi
    done

    if [[ "$ok" -eq 1 ]]; then
      break
    fi

    echo "[$(date '+%F %T')] Waiting for GPUs [$ids_csv] free >= ${min_free}MiB ..."
    nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits || true
    sleep "$CHECK_INTERVAL_SEC"
  done
}

ensure_vllm_port_available() {
  local requested_port="$1"
  local max_tries="${2:-200}"
  if [[ ! "$requested_port" =~ ^[0-9]+$ ]]; then
    echo "ERROR: VLLM_PORT must be an integer, got: $requested_port" >&2
    exit 1
  fi
  local candidate="$requested_port"
  local try_idx=0
  while (( try_idx < max_tries )); do
    if python - "$VLLM_BIND_HOST" "$candidate" <<'PY'
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    sock.bind((host, port))
except OSError:
    raise SystemExit(1)
finally:
    sock.close()
raise SystemExit(0)
PY
    then
      if (( try_idx > 0 )); then
        echo "[$(date '+%F %T')] Port $requested_port is already in use; switching to $candidate"
      fi
      VLLM_API_PORT="$candidate"
      return 0
    fi
    candidate=$((candidate + 1))
    try_idx=$((try_idx + 1))
  done
  echo "ERROR: Failed to find a free port from $requested_port in next $max_tries candidates." >&2
  exit 1
}

wait_for_gpus "$GPU_IDS_STR" "$MIN_FREE_MIB"
ensure_vllm_port_available "$VLLM_API_PORT"

cleanup() {
  set +e
  if [[ -n "${VLLM_PID:-}" ]]; then
    echo "[$(date '+%F %T')] Stopping vLLM server PID=$VLLM_PID"
    kill "$VLLM_PID" 2>/dev/null || true
    pkill -P "$VLLM_PID" 2>/dev/null || true
    for _ in $(seq 1 10); do
      if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    if kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "Process PID=$VLLM_PID still alive; sending SIGKILL"
      kill -KILL "$VLLM_PID" 2>/dev/null || true
    fi
    wait "$VLLM_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "[$(date '+%F %T')] GPUs ready; starting vLLM server"
VLLM_EXTRA_ARGS=()
if [[ "$VLLM_ENFORCE_EAGER" == "true" ]]; then
  VLLM_EXTRA_ARGS+=(--enforce_eager true)
fi
env -u VLLM_PORT CUDA_VISIBLE_DEVICES="$VLLM_GPU_ID" \
trl vllm-serve \
  --model "$MODEL_PATH" \
  --dtype bfloat16 \
  --max_model_len "$VLLM_MAX_MODEL_LEN" \
  --gpu_memory_utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
  --trust_remote_code true \
  --host "$VLLM_BIND_HOST" \
  --port "$VLLM_API_PORT" \
  "${VLLM_EXTRA_ARGS[@]}" \
  --log_level warning \
  &
VLLM_PID=$!

echo "[$(date '+%F %T')] vLLM server PID=$VLLM_PID; waiting for readiness"
if command -v curl >/dev/null 2>&1; then
  healthy=0
  if (( VLLM_HEALTH_POLL_SEC < 1 )); then
    VLLM_HEALTH_POLL_SEC=1
  fi
  local_retries=$(( VLLM_HEALTH_MAX_WAIT_SEC / VLLM_HEALTH_POLL_SEC ))
  if (( local_retries < 1 )); then
    local_retries=1
  fi
  for _ in $(seq 1 "$local_retries"); do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
      echo "[$(date '+%F %T')] ERROR: vLLM process exited before becoming healthy (PID=$VLLM_PID)." >&2
      exit 1
    fi
    if curl -sf "http://${VLLM_CLIENT_HOST}:${VLLM_API_PORT}/health" >/dev/null; then
      echo "[$(date '+%F %T')] vLLM server is healthy"
      healthy=1
      break
    fi
    sleep "$VLLM_HEALTH_POLL_SEC"
  done
  if [[ "$healthy" -ne 1 ]]; then
    echo "[$(date '+%F %T')] ERROR: vLLM server did not become healthy on http://${VLLM_CLIENT_HOST}:${VLLM_API_PORT}/health" >&2
    exit 1
  fi
else
  sleep 60
fi

echo "[$(date '+%F %T')] Starting training (GRPO + E2H sampler)"
CUDA_VISIBLE_DEVICES="$TRAIN_GPU_IDS_STR" \
accelerate launch \
  --mixed_precision bf16 \
  --num_machines 1 \
  --num_processes "$TRAIN_NUM_PROCESSES" \
  --dynamo_backend no \
  main.py \
  mode=train \
  model="$MODEL_KEY" \
  "model.args.model_name_or_path=${MODEL_PATH}" \
  task="$TASK_KEY" \
  "${OUTPUT_DIR_OVERRIDES[@]}" \
  algorithm.e2h_args.curriculum_schedule="$CURRICULUM_SCHEDULE" \
  "algorithm.args.per_device_train_batch_size=${TRAIN_PER_DEVICE_BATCH_SIZE}" \
  +algorithm.args.vllm_server_host="$VLLM_CLIENT_HOST" \
  +algorithm.args.vllm_server_port="$VLLM_API_PORT" \
  +algorithm.args.vllm_server_base_url="http://${VLLM_CLIENT_HOST}:${VLLM_API_PORT}" \
  "${EXTRA_TRAIN_OVERRIDES_ARR[@]}" \
  "${SPLIT_BATCHES_OVERRIDES[@]}" \
  "${WANDB_OVERRIDES[@]}"

echo "[$(date '+%F %T')] Training finished; stopping vLLM server"
cleanup
unset VLLM_PID

if [[ "$RUN_FINAL_TEST" != "true" ]]; then
  echo "[$(date '+%F %T')] Skipping final evaluation because RUN_FINAL_TEST=$RUN_FINAL_TEST"
  echo "[$(date '+%F %T')] Done"
  exit 0
fi

echo "[$(date '+%F %T')] Starting evaluation (vLLM TP=$EVAL_TP_SIZE across GPUs: $EVAL_GPU_IDS_STR)"
CUDA_VISIBLE_DEVICES="$EVAL_GPU_IDS_STR" \
accelerate launch \
  --mixed_precision bf16 \
  --num_machines 1 \
  --num_processes 1 \
  --dynamo_backend no \
  main.py \
  mode=test \
  model="$MODEL_KEY" \
  "model.args.model_name_or_path=${MODEL_PATH}" \
  task="$TASK_KEY" \
  "${OUTPUT_DIR_OVERRIDES[@]}" \
  algorithm.e2h_args.curriculum_schedule="$CURRICULUM_SCHEDULE" \
  "algorithm.args.test_tensor_parallel_size=${EVAL_TP_SIZE}" \
  "${EXTRA_TEST_OVERRIDES_ARR[@]}"

echo "[$(date '+%F %T')] Done"
