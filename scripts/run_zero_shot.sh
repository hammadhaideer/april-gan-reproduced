#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

dataset="${1:-both}"
gpu_id="${2:-0}"

case "$dataset" in
  mvtec|visa|both) ;;
  *)
    echo "Usage: bash scripts/run_zero_shot.sh {mvtec|visa|both} [GPU_ID]" >&2
    exit 2
    ;;
esac

: "${APRILGAN_DATA_ROOT:?Set APRILGAN_DATA_ROOT to the parent of mvtec_ad and visa}"
: "${APRILGAN_CLIP_CHECKPOINT:?Set APRILGAN_CLIP_CHECKPOINT to ViT-L-14-336px.pt}"

expected_clip_sha="3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02"

if [[ ! -f "$APRILGAN_CLIP_CHECKPOINT" ]]; then
  echo "CLIP checkpoint not found: $APRILGAN_CLIP_CHECKPOINT" >&2
  exit 1
fi

actual_clip_sha="$(sha256sum "$APRILGAN_CLIP_CHECKPOINT" | awk '{print $1}')"
if [[ "$actual_clip_sha" != "$expected_clip_sha" ]]; then
  echo "CLIP checkpoint checksum mismatch." >&2
  echo "Expected: $expected_clip_sha" >&2
  echo "Actual:   $actual_clip_sha" >&2
  exit 1
fi

clip_cache="${XDG_CACHE_HOME:-${HOME}/.cache}/clip"
cached_clip="$clip_cache/ViT-L-14-336px.pt"
mkdir -p "$clip_cache"

if [[ -e "$cached_clip" || -L "$cached_clip" ]]; then
  cached_sha="$(sha256sum "$cached_clip" | awk '{print $1}')"
  if [[ "$cached_sha" != "$expected_clip_sha" ]]; then
    echo "Existing cache file has the wrong checksum: $cached_clip" >&2
    exit 1
  fi
else
  ln -s "$APRILGAN_CLIP_CHECKPOINT" "$cached_clip"
fi

prepare_dataset() {
  local name="$1"
  local source_dir
  local link_path="$repo_root/data/$name"

  if [[ "$name" == "mvtec" ]]; then
    source_dir="$APRILGAN_DATA_ROOT/mvtec_ad"
  else
    source_dir="$APRILGAN_DATA_ROOT/visa"
  fi

  if [[ ! -d "$source_dir" ]]; then
    echo "Dataset directory not found: $source_dir" >&2
    exit 1
  fi

  if [[ -e "$link_path" && ! -L "$link_path" ]]; then
    echo "Refusing to replace non-symlink path: $link_path" >&2
    exit 1
  fi

  ln -sfn "$source_dir" "$link_path"
  python "data/$name.py"
}

run_dataset() {
  local name="$1"
  local checkpoint
  local output_dir="./outputs/zero_shot/$name"

  prepare_dataset "$name"

  if [[ "$name" == "mvtec" ]]; then
    checkpoint="./exps/pretrained/visa_pretrained.pth"
  else
    checkpoint="./exps/pretrained/mvtec_pretrained.pth"
  fi

  mkdir -p "$output_dir"
  echo "Running $name zero-shot evaluation on GPU $gpu_id"

  CUDA_VISIBLE_DEVICES="$gpu_id" python -u test.py \
    --mode zero_shot \
    --dataset "$name" \
    --data_path "./data/$name" \
    --save_path "$output_dir" \
    --config_path ./open_clip/model_configs/ViT-L-14-336.json \
    --checkpoint_path "$checkpoint" \
    --model ViT-L-14-336 \
    --features_list 6 12 18 24 \
    --pretrained openai \
    --image_size 518 \
    --seed 10
}

if [[ "$dataset" == "both" ]]; then
  run_dataset mvtec
  run_dataset visa
else
  run_dataset "$dataset"
fi
