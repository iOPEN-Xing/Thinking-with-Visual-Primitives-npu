#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ $# -lt 1 ]]; then
  echo "Usage: NPROC_PER_NODE=8 bash scripts/launch_npu.sh <entrypoint.py> [args...]"
  echo "Example: NPROC_PER_NODE=8 bash scripts/launch_npu.sh pretraining/train_pretrain.py --config configs/npu/pretrain_910b.yaml"
  exit 2
fi

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  for candidate in \
    /usr/local/Ascend/ascend-toolkit/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/latest/set_env.sh; do
    if [[ -f "${candidate}" ]]; then
      # shellcheck disable=SC1090
      source "${candidate}"
      break
    fi
  done
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export TOKENIZERS_PARALLELISM=false
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29500}"
ENTRYPOINT="$1"
shift

if [[ ! "${NPROC_PER_NODE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NPROC_PER_NODE must be a positive integer, got: ${NPROC_PER_NODE}" >&2
  exit 2
fi

if [[ ! "${MASTER_PORT}" =~ ^[0-9]+$ ]] \
  || (( MASTER_PORT < 1 || MASTER_PORT > 65535 )); then
  echo "MASTER_PORT must be an integer in [1, 65535], got: ${MASTER_PORT}" >&2
  exit 2
fi

if [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
  if [[ ! "${ASCEND_RT_VISIBLE_DEVICES}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "ASCEND_RT_VISIBLE_DEVICES must contain comma-separated ascending device IDs without spaces, got: ${ASCEND_RT_VISIBLE_DEVICES}" >&2
    exit 2
  fi

  IFS=',' read -r -a VISIBLE_DEVICE_IDS <<< "${ASCEND_RT_VISIBLE_DEVICES}"
  PREVIOUS_DEVICE_ID=-1
  for DEVICE_ID in "${VISIBLE_DEVICE_IDS[@]}"; do
    DEVICE_ID_NUMBER=$((10#${DEVICE_ID}))
    if (( DEVICE_ID_NUMBER <= PREVIOUS_DEVICE_ID )); then
      echo "ASCEND_RT_VISIBLE_DEVICES must contain comma-separated ascending device IDs without duplicates, got: ${ASCEND_RT_VISIBLE_DEVICES}" >&2
      exit 2
    fi
    PREVIOUS_DEVICE_ID="${DEVICE_ID_NUMBER}"
  done
  if (( NPROC_PER_NODE > ${#VISIBLE_DEVICE_IDS[@]} )); then
    echo "NPROC_PER_NODE=${NPROC_PER_NODE}, but only ${#VISIBLE_DEVICE_IDS[@]} NPU(s) are visible via ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}" >&2
    exit 2
  fi
fi

if [[ ! -f "${ENTRYPOINT}" ]]; then
  echo "Entrypoint not found: ${ENTRYPOINT}" >&2
  exit 2
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 2
fi

echo "[TVP NPU launcher] python=${PYTHON_BIN} entrypoint=${ENTRYPOINT} visible_npus=${ASCEND_RT_VISIBLE_DEVICES:-all} nproc_per_node=${NPROC_PER_NODE} master_port=${MASTER_PORT}"

if [[ "${NPROC_PER_NODE}" == "1" ]]; then
  exec "${PYTHON_BIN}" "${ENTRYPOINT}" "$@"
fi

exec "${PYTHON_BIN}" -m torch.distributed.run \
  --nnodes=1 \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  "${ENTRYPOINT}" "$@"
