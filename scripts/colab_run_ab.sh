#!/usr/bin/env bash
# ==============================================================================
# Colab / Cloud Single-GPU One-Command A/B Evaluation Runner (Gemma 4 + vLLM)
#
# 1) Build the offline bundle on local macOS (packs repos, tasks, subset & harness):
#    COPYFILE_DISABLE=1 tar -czf gemma4_ab_bundle.tar.gz \
#      configs/ab_subset.json configs/eval_requirements.txt data/public/tasks.jsonl \
#      data/repos/fastapi data/repos/rich data/repos/requests data/repos/httpx \
#      posttraining/cells/st_task.py \
#      scripts/oracle_hint.py scripts/eval_schema.py scripts/eval_harness.py \
#      scripts/calibrate_subset.py scripts/agent_v2.py scripts/run_ab_eval.py \
#      scripts/analyze_ab.py scripts/colab_run_ab.sh
#
# 2) Recommended on Colab: create an isolated lightweight eval venv (decouples pytest/pydantic
#    from vLLM's runtime dependencies) and launch:
#    python3 -m venv /content/eval-venv && /content/eval-venv/bin/pip install -q -r /content/work/configs/eval_requirements.txt
#    EVAL_PYTHON="/content/eval-venv/bin/python3" BUNDLE_TAR="/content/drive/MyDrive/gemma4_ab_bundle.tar.gz" bash scripts/colab_run_ab.sh
#
# 3) Switch to MoE Gemma-4-26B-A4B-it (one-liner):
#    MODEL_ID="google/gemma-4-26B-A4B-it" EVAL_PYTHON="/content/eval-venv/bin/python3" bash scripts/colab_run_ab.sh
#
# 4) Enable FP8 KV cache on Colab A100 80GB (one-liner):
#    KV_CACHE_DTYPE="fp8" EVAL_PYTHON="/content/eval-venv/bin/python3" bash scripts/colab_run_ab.sh
# ==============================================================================

set -euo pipefail

MODEL_ID="${MODEL_ID:-google/gemma-4-31B-it}"
WORK_DIR="${WORK_DIR:-/content/work}"
DRIVE_OUT_DIR="${DRIVE_OUT_DIR:-/content/drive/MyDrive/gemma4_ab_results}"
BUNDLE_TAR="${BUNDLE_TAR:-}"
PORT="${PORT:-8000}"
CONCURRENCY="${CONCURRENCY:-4}"
N_SAMPLES="${N_SAMPLES:-4}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
SEED="${SEED:-42}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-}"
EVAL_PYTHON="${EVAL_PYTHON:-${PYTHON_BIN:-python3}}"
PREFLIGHT_CALIBRATE="${PREFLIGHT_CALIBRATE:-1}"
MIN_CLEAN_TASKS="${MIN_CLEAN_TASKS:-30}"
CALIBRATE_WORKERS="${CALIBRATE_WORKERS:-8}"
READY_TIMEOUT_SEC="${READY_TIMEOUT_SEC:-900}"

RUN_SLUG="$(echo "${MODEL_ID}" | tr '/:' '__')"
LOCAL_OUT_DIR="${WORK_DIR}/ab_outputs/${RUN_SLUG}"
VLLM_LOG="${LOCAL_OUT_DIR}/vllm_server.log"
BASE_URL="http://127.0.0.1:${PORT}"
VLLM_PID=""

cleanup() {
  local exit_code=$?
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[colab_run_ab] Shutting down vLLM server (PID=${VLLM_PID})..."
    kill -TERM "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
  exit "${exit_code}"
}
trap cleanup EXIT INT TERM

sync_to_drive() {
  if [[ -n "${DRIVE_OUT_DIR}" ]]; then
    mkdir -p "${DRIVE_OUT_DIR}/${RUN_SLUG}"
    cp -Rf "${LOCAL_OUT_DIR}/." "${DRIVE_OUT_DIR}/${RUN_SLUG}/"
    sync
    echo "[colab_run_ab] Synced artifacts to ${DRIVE_OUT_DIR}/${RUN_SLUG}"
  fi
}

mkdir -p "${WORK_DIR}" "${LOCAL_OUT_DIR}"

if [[ -n "${BUNDLE_TAR}" ]]; then
  if [[ ! -f "${BUNDLE_TAR}" ]]; then
    echo "ERROR: BUNDLE_TAR does not exist: ${BUNDLE_TAR}" >&2
    exit 1
  fi
  if [[ ! -f "${WORK_DIR}/configs/ab_subset.json" ]]; then
    echo "[colab_run_ab] Extracting ${BUNDLE_TAR} into ${WORK_DIR}..."
    tar -xzf "${BUNDLE_TAR}" -C "${WORK_DIR}"
  fi
fi

cd "${WORK_DIR}"

for req_path in \
  "configs/ab_subset.json" \
  "data/public/tasks.jsonl" \
  "data/repos" \
  "posttraining/cells/st_task.py" \
  "scripts/calibrate_subset.py" \
  "scripts/run_ab_eval.py" \
  "scripts/analyze_ab.py"; do
  if [[ ! -e "${req_path}" ]]; then
    echo "ERROR: Required workspace path missing under ${WORK_DIR}: ${req_path}" >&2
    exit 1
  fi
done

# Preflight Gate (Zero-GPU): verify 32-task Gold/Null calibration inside EVAL_PYTHON before launching vLLM
if [[ "${PREFLIGHT_CALIBRATE}" == "1" ]]; then
  echo "[colab_run_ab] Running preflight Gold/Null calibration on configs/ab_subset.json (min_clean=${MIN_CLEAN_TASKS})..."
  "${EVAL_PYTHON}" scripts/calibrate_subset.py \
    --subset configs/ab_subset.json \
    --tasks data/public/tasks.jsonl \
    --repos-root data/repos \
    --workers "${CALIBRATE_WORKERS}" \
    --min-clean "${MIN_CLEAN_TASKS}" \
    --report-out "${LOCAL_OUT_DIR}/preflight_calibration_report.json" \
    --no-write-subset \
    --fail-below-min-clean
  echo "[colab_run_ab] Preflight calibration passed (>= ${MIN_CLEAN_TASKS} clean tasks)."
fi

VLLM_ARGS=(
  serve "${MODEL_ID}"
  --port "${PORT}"
  --max-model-len 24576
  --enable-prefix-caching
  --async-scheduling
  --reasoning-parser gemma4
  --limit-mm-per-prompt '{"image": 0, "audio": 0}'
  --max-num-seqs 8
)
if [[ -n "${KV_CACHE_DTYPE}" ]]; then
  VLLM_ARGS+=(--kv-cache-dtype "${KV_CACHE_DTYPE}")
fi

echo "[colab_run_ab] Launching vLLM: vllm ${VLLM_ARGS[*]}"
vllm "${VLLM_ARGS[@]}" >"${VLLM_LOG}" 2>&1 &
VLLM_PID=$!

echo "[colab_run_ab] Waiting for ${BASE_URL}/v1/models (timeout=${READY_TIMEOUT_SEC}s)..."
elapsed=0
until curl -fsS "${BASE_URL}/v1/models" >/dev/null 2>&1; do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely during startup. Last 60 log lines:" >&2
    tail -n 60 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  if (( elapsed >= READY_TIMEOUT_SEC )); then
    echo "ERROR: Timed out waiting for vLLM readiness after ${READY_TIMEOUT_SEC}s." >&2
    tail -n 60 "${VLLM_LOG}" >&2 || true
    exit 1
  fi
  sleep 5
  elapsed=$(( elapsed + 5 ))
done
echo "[colab_run_ab] vLLM server is ready after ${elapsed}s."

# Gate 0: 2-task end-to-end smoke check — abort immediately on any request/infra failure before burning CUs
echo "[colab_run_ab] Running 2-task smoke validation..."
"${EVAL_PYTHON}" scripts/run_ab_eval.py \
  --subset configs/ab_subset.json \
  --tasks data/public/tasks.jsonl \
  --repos-root data/repos \
  --arm baseline \
  --base-url "${BASE_URL}" \
  --model "${MODEL_ID}" \
  --out-dir "${LOCAL_OUT_DIR}/_smoke_limit2" \
  --max-tokens "${MAX_TOKENS}" \
  --seed "${SEED}" \
  --concurrency 2 \
  --limit 2 \
  --fail-on-infra-error
echo "[colab_run_ab] Smoke check passed."

# Seed baseline JSONL from smoke check only when starting fresh (never overwrite existing --resume progress)
if [[ ! -s "${LOCAL_OUT_DIR}/baseline_trajectories.jsonl" ]]; then
  cp -f "${LOCAL_OUT_DIR}/_smoke_limit2/baseline_trajectories.jsonl" "${LOCAL_OUT_DIR}/baseline_trajectories.jsonl"
  cp -f "${LOCAL_OUT_DIR}/_smoke_limit2/baseline_telemetry.jsonl" "${LOCAL_OUT_DIR}/baseline_telemetry.jsonl"
fi

echo "[colab_run_ab] === Arm 1/3: baseline ==="
"${EVAL_PYTHON}" scripts/run_ab_eval.py \
  --subset configs/ab_subset.json \
  --tasks data/public/tasks.jsonl \
  --repos-root data/repos \
  --arm baseline \
  --base-url "${BASE_URL}" \
  --model "${MODEL_ID}" \
  --out-dir "${LOCAL_OUT_DIR}" \
  --max-tokens "${MAX_TOKENS}" \
  --seed "${SEED}" \
  --concurrency "${CONCURRENCY}" \
  --resume
sync_to_drive

echo "[colab_run_ab] === Arm 2/3: harness_v2_repair ==="
"${EVAL_PYTHON}" scripts/run_ab_eval.py \
  --subset configs/ab_subset.json \
  --tasks data/public/tasks.jsonl \
  --repos-root data/repos \
  --arm harness_v2_repair \
  --base-url "${BASE_URL}" \
  --model "${MODEL_ID}" \
  --out-dir "${LOCAL_OUT_DIR}" \
  --max-attempts 3 \
  --max-tokens "${MAX_TOKENS}" \
  --seed "${SEED}" \
  --concurrency "${CONCURRENCY}" \
  --resume
sync_to_drive

echo "[colab_run_ab] === Arm 3/3: harness_v2_bon (n=${N_SAMPLES}) ==="
"${EVAL_PYTHON}" scripts/run_ab_eval.py \
  --subset configs/ab_subset.json \
  --tasks data/public/tasks.jsonl \
  --repos-root data/repos \
  --arm harness_v2_bon \
  --base-url "${BASE_URL}" \
  --model "${MODEL_ID}" \
  --out-dir "${LOCAL_OUT_DIR}" \
  --n-samples "${N_SAMPLES}" \
  --max-tokens "${MAX_TOKENS}" \
  --seed "${SEED}" \
  --concurrency "${CONCURRENCY}" \
  --grade-all-candidates \
  --resume
sync_to_drive

echo "[colab_run_ab] === Phase 3 Quantitative Analysis & Gate Verdict ==="
"${EVAL_PYTHON}" scripts/analyze_ab.py \
  --run-dir "${LOCAL_OUT_DIR}" \
  --subset configs/ab_subset.json \
  --out-md "${LOCAL_OUT_DIR}/ab_analysis_report.md" \
  --out-json "${LOCAL_OUT_DIR}/ab_analysis_report.json"
sync_to_drive

echo "[colab_run_ab] All 3 arms + analysis report completed. Results saved in ${LOCAL_OUT_DIR} and ${DRIVE_OUT_DIR}/${RUN_SLUG}"
