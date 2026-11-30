#!/usr/bin/env bash
set -euo pipefail
: "${OSS_CONFIG:=/input/workspace/.secrets/rlinf-oss.conf}"
: "${CLOUD_WORK:=/tmp/rlinf-g1}"
: "${GPU_COUNT:=8}"
: "${JOB_MODE:=env-only}"
: "${ALGORITHM:=recap}"
: "${RUN_ID:?Set RUN_ID}"
: "${RELEASE_MANIFEST:=$PWD/assets/manifest.json}"
[[ -r "$OSS_CONFIG" ]] || { echo "Missing mounted private OSS config: $OSS_CONFIG" >&2; exit 2; }
export OSS_CONFIG CLOUD_WORK GPU_COUNT JOB_MODE ALGORITHM RUN_ID RELEASE_MANIFEST
export OSSUTIL
OSSUTIL="$(python3 prepare_ossutil.py)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline PYTHONUNBUFFERED=1

if [[ "$ALGORITHM" == grana ]]; then
  if [[ -n "${WANDB_API_KEY:-}" ]] || { [[ -r "$HOME/.netrc" ]] && grep -q "machine api.wandb.ai" "$HOME/.netrc"; }; then
    export WANDB_MODE=online
  elif [[ -s /input/workspace/.secrets/wandb-api-key ]]; then
    WANDB_API_KEY=$(</input/workspace/.secrets/wandb-api-key)
    export WANDB_API_KEY WANDB_MODE=online
  else
    echo "W&B credentials unavailable. Grana loss and checkpoints will be logged to OSS." >&2
  fi
fi
