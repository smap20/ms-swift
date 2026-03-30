#!/usr/bin/env bash
set -euo pipefail

SHARED_ENV_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SHARED_ENV_REPO_ROOT=$(cd -- "${SHARED_ENV_SCRIPT_DIR}/.." && pwd)

VENV_DIR="${VENV_DIR:-${SHARED_ENV_REPO_ROOT}/.venv}"
CACHE_ROOT="${CACHE_ROOT:-${SHARED_ENV_REPO_ROOT}/.cache}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SWIFT_EXTRAS="${SWIFT_EXTRAS:-}"
UV_TORCH_BACKEND="${UV_TORCH_BACKEND:-auto}"
UV_LINK_MODE="${UV_LINK_MODE:-copy}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-${CACHE_ROOT}/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${CACHE_ROOT}/pip}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${CACHE_ROOT}/modelscope}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TORCH_HOME="${TORCH_HOME:-${CACHE_ROOT}/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${CACHE_ROOT}/triton}"

mkdir -p \
  "${UV_CACHE_DIR}" \
  "${PIP_CACHE_DIR}" \
  "${MODELSCOPE_CACHE}" \
  "${HF_DATASETS_CACHE}" \
  "${HUGGINGFACE_HUB_CACHE}" \
  "${TRANSFORMERS_CACHE}" \
  "${TORCH_HOME}" \
  "${TRITON_CACHE_DIR}"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required but was not found in PATH." >&2
  exit 1
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python interpreter '${PYTHON_BIN}' was not found." >&2
  exit 1
fi

PYTHON_PATH=$(command -v -- "${PYTHON_BIN}")
RESOLVED_PYTHON_PATH=$(readlink -f -- "${PYTHON_PATH}")
EXPECTED_VENV_HOME=$(dirname -- "${RESOLVED_PYTHON_PATH}")

recreate_venv=0
if [ -f "${VENV_DIR}/pyvenv.cfg" ]; then
  existing_home=$(awk -F' = ' '/^home = / {print $2}' "${VENV_DIR}/pyvenv.cfg" || true)
  if [ -n "${existing_home}" ] && [ "${existing_home}" != "${EXPECTED_VENV_HOME}" ]; then
    recreate_venv=1
  fi
fi

if [ ! -x "${VENV_DIR}/bin/python" ] || [ "${recreate_venv}" -eq 1 ]; then
  uv venv \
    --clear \
    --relocatable \
    --no-managed-python \
    --no-python-downloads \
    --python "${RESOLVED_PYTHON_PATH}" \
    --cache-dir "${UV_CACHE_DIR}" \
    "${VENV_DIR}"
fi

install_args=(
  --python "${VENV_DIR}/bin/python"
  --cache-dir "${UV_CACHE_DIR}"
  --link-mode "${UV_LINK_MODE}"
  --torch-backend "${UV_TORCH_BACKEND}"
  --editable "${SHARED_ENV_REPO_ROOT}"
)

if [ -n "${SWIFT_EXTRAS}" ]; then
  IFS=',' read -r -a extras <<< "${SWIFT_EXTRAS}"
  for extra in "${extras[@]}"; do
    install_args+=(--extra "${extra}")
  done
fi

uv pip install "${install_args[@]}"

cat <<EOF
Shared environment is ready.
Repo root:        ${SHARED_ENV_REPO_ROOT}
Virtualenv:       ${VENV_DIR}
Python:           $("${VENV_DIR}/bin/python" -c 'import sys; print(sys.version.split()[0])')
MODELSCOPE_CACHE: ${MODELSCOPE_CACHE}
HF_HOME:          ${HF_HOME}
TORCH_HOME:       ${TORCH_HOME}

Activate it with:
source scripts/activate_shared_env.sh

Optional knobs:
  PYTHON_BIN=python3.11
  SWIFT_EXTRAS=eval,ray
  UV_TORCH_BACKEND=cu128
EOF
