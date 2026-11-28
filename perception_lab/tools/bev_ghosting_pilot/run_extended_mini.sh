#!/usr/bin/env bash
# Fixed R50, no training. Score feature branches and box-history controls from each real fault run.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: run_extended_mini.sh <nuScenes mini root> [output directory]" >&2
  exit 2
fi
pilot="$(cd "$(dirname "$0")" && pwd)"
lab="$(cd "$pilot/../.." && pwd)"
data="$(cd "$1" && pwd)"
out="${2:-$lab/runs/extended_ghosting_mini}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
src="${BEV_SOURCE:-$lab/third_party/bevfusion_4090}"
gpu_python="${BEV_PYTHON:-$lab/envs/bevfusion/bin/python}"
eval_python="${NUSC_PYTHON:-$lab/envs/nuscenes_eval/bin/python}"
cfg="${BEV_CONFIG:-$src/configs/nuscenes/det/transfusion/secfpn/camera+lidar/resnet50/convfuser.yaml}"
ckpt="${BEV_CHECKPOINT:-$lab/checkpoints/deployment_4090/nvidia/model/resnet50/bevfusion-det.pth}"
packets="${PILOT_PACKETS:-$lab/reports/deployment_4090_20261008/inputs/mini_val_packets.json}"
for file in "$cfg" "$ckpt" "$packets" "$eval_python" "$gpu_python"; do
  if [[ ! -f "$file" ]]; then
    echo "Required input unavailable: $file" >&2
    exit 2
  fi
done
for condition in front-black front-black-sector; do
  dst="$out/$condition"
  PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}" "$gpu_python" "$pilot/extended_inference.py" \
    --dataroot "$data" --condition "$condition" --sweeps 9 --sector-half-deg 30 \
    --history-s 2.0 --half-life-s 2.0 --config "$cfg" --checkpoint "$ckpt" --out-dir "$dst"
  "$eval_python" "$pilot/extended_replay.py" --meta "$data/v1.0-mini" --packets "$packets" \
    --horizon 2.0 --model-results "$dst/results_nusc.json" --out "$dst/box_metrics.json"
  "$eval_python" "$pilot/extended_replay.py" --meta "$data/v1.0-mini" --packets "$packets" \
    --horizon 2.0 --feature-current "$dst/results_nusc.json" --feature-velocity "$dst/motion_feature/results_nusc.json" \
    --feature-soft "$dst/soft_feature/results_nusc.json" --out "$dst/feature_metrics.json"
done
