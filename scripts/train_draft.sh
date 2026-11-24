#!/usr/bin/env bash
set -euo pipefail

PRESET=${1:-open3}
if [[ $# -ge 1 ]]; then
  shift
fi

case "$PRESET" in
  open3|mixed|hpsv2|clipscore|pickscore|aesthetic|imagereward|hpsv3|deqa) ;;
  -h|--help)
    echo "Usage: bash scripts/train_draft.sh [open3|mixed|<reward>] [extra config flags...]" >&2
    echo "  open3 (default): Paper SD3.5-M Open3 DRaFT-1 baseline (PickScore/26 + CLIPScore + HPSv2.1, 300 updates)" >&2
    echo "  mixed:           Weighted public rewards via MIXED_REWARDS='reward[=weight],...'" >&2
    echo "  <reward>:        Single public reward (hpsv2, clipscore, pickscore, aesthetic, imagereward, hpsv3, deqa)" >&2
    exit 0
    ;;
  *)
    echo "Unknown DRaFT preset: $PRESET (choose open3, mixed, or a single public reward)" >&2
    exit 2
    ;;
esac

if [[ "$PRESET" == "mixed" ]]; then
  export PUBLIC_MIXED_REWARDS=${MIXED_REWARDS:-pickscore=1,clipscore=1,hpsv2=1}
fi

NPROC=${NPROC:-8}
if [[ -z "${UPDATES+x}" ]]; then
  [[ "$PRESET" == "open3" || "$PRESET" == "mixed" ]] && UPDATES=300 || UPDATES=100
fi
OUTPUT_DIR=${OUTPUT_DIR:-outputs/draft/sd35_${PRESET}}
MODEL=${MODEL:-}
PYTHON=${PYTHON:-python}

[[ "$NPROC" =~ ^[1-9][0-9]*$ ]] || { echo "NPROC must be a positive integer" >&2; exit 2; }
[[ "$UPDATES" =~ ^[1-9][0-9]*$ ]] || { echo "UPDATES must be a positive integer" >&2; exit 2; }

export PUBLIC_N_GPUS="$NPROC"
export PUBLIC_POLICY_WORLD_SIZE="$NPROC"
export PUBLIC_LAUNCH_WORLD_SIZE="$NPROC"
export ZIMAGE_HEAVY_BRIDGE=0
export ZIMAGE_HEAVY_DIFF_BRIDGE=0
export WANDB_MODE=${WANDB_MODE:-offline}

"$PYTHON" scripts/prepare_pickapic_prompts.py --quiet

if [[ "$PRESET" == "mixed" ]]; then
  REWARD_NAMES=$(
    "$PYTHON" - <<'PY'
import importlib.util
from pathlib import Path

path = Path("config/mixed.py")
spec = importlib.util.spec_from_file_location("_draft_mixed_check", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print("\n".join(module.parse_reward_spec()))
PY
  )
  while IFS= read -r reward; do
    [[ -n "$reward" ]] || continue
    "$PYTHON" scripts/check_reward_setup.py --reward "$reward" --backbone sd35
  done <<< "$REWARD_NAMES"
else
  "$PYTHON" scripts/check_reward_setup.py --reward "$PRESET" --backbone sd35
fi

CMD=(
  "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC"
  scripts/train_draft_sd35m.py
  --config "config/draft.py:sd35_${PRESET}"
  --config.num_epochs="$UPDATES"
  --config.save_dir="$OUTPUT_DIR"
)
if [[ "${SMOKE_TEST:-0}" == "1" ]]; then
  CMD+=(
    --config.debug=true
    --config.num_epochs=1
    --config.draft.distinct_prompt_groups=1
    --config.draft.trajectories_per_prompt="$NPROC"
    --config.draft.trajectories_per_update="$NPROC"
    --config.draft.micro_batch_size=1
    --config.draft.gradient_accumulation_steps=1
  )
fi
if [[ -n "$MODEL" ]]; then
  CMD+=(--config.pretrained.model="$MODEL")
fi
CMD+=("$@")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

"${CMD[@]}"
