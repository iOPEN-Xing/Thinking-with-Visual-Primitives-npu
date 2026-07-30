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

if [[ ! -f "${ENTRYPOINT}" ]]; then
  echo "Entrypoint not found: ${ENTRYPOINT}" >&2
  exit 2
fi

if [[ "${NPROC_PER_NODE}" == "1" ]]; then
  exec "${PYTHON_BIN}" "${ENTRYPOINT}" "$@"
fi

exec "${PYTHON_BIN}" -m torch.distributed.run \
  --nnodes=1 \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  "${ENTRYPOINT}" "$@"
