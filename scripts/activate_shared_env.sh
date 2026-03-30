#!/usr/bin/env bash

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Run this script with 'source scripts/activate_shared_env.sh'." >&2
  exit 1
fi

SHARED_ENV_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SHARED_ENV_REPO_ROOT=$(cd -- "${SHARED_ENV_SCRIPT_DIR}/.." && pwd)

VENV_DIR="${VENV_DIR:-${SHARED_ENV_REPO_ROOT}/.venv}"
CACHE_ROOT="${CACHE_ROOT:-${SHARED_ENV_REPO_ROOT}/.cache}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-${CACHE_ROOT}/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${CACHE_ROOT}/pip}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${CACHE_ROOT}/modelscope}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TORCH_HOME="${TORCH_HOME:-${CACHE_ROOT}/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_ROOT}/triton}"

if [ ! -f "${VENV_DIR}/bin/activate" ]; then
  echo "Shared virtualenv was not found at ${VENV_DIR}." >&2
  echo "Run 'bash scripts/setup_shared_env.sh' first." >&2
  return 1
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
