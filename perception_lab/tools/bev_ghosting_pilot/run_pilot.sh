#!/usr/bin/env bash
# Run from CARperception/perception_lab after unpacking this bundle.
set -eu
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "Usage: bash /path/to/pilot/run_pilot.sh /path/to/nuScenes [output-directory]" >&2
  exit 2
fi
pilot="$(cd "$(dirname "$0")" && pwd)"
data_root="$(cd "$1" && pwd)"
out_dir="${2:-runs/bev_front_blackout_${PILOT_LEVEL:-black}_${PILOT_MOTION:-ego}}"
mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
src="${BEV_SOURCE:-$PWD/third_party/bevfusion_4090}"
gpu_python="${BEV_PYTHON:-$PWD/envs/bevfusion/bin/python}"
eval_python="${NUSC_PYTHON:-$PWD/envs/nuscenes_eval/bin/python}"
cfg="${BEV_CONFIG:-$src/configs/nuscenes/det/transfusion/secfpn/camera+lidar/resnet50/convfuser.yaml}"
ckpt="${BEV_CHECKPOINT:-$PWD/checkpoints/deployment_4090/nvidia/model/resnet50/bevfusion-det.pth}"
events="${PILOT_EVENTS:-$pilot/examples/val_events.json}"
for required in "$gpu_python" "$eval_python" "$cfg" "$ckpt" "$events"; do
  if [ ! -f "$required" ]; then
    echo "Required local file unavailable: $required" >&2
    exit 2
  fi
done
"$eval_python" "$pilot/make_infos.py" --dataroot "$data_root" --manifest "$events" --out "$out_dir/infos.pkl"
branches=(B C D)
lidar_args=()
if [ -n "${LIDAR_CONFIG:-}" ] || [ -n "${LIDAR_CHECKPOINT:-}" ]; then
  if [ ! -f "${LIDAR_CONFIG:-}" ] || [ ! -f "${LIDAR_CHECKPOINT:-}" ]; then
    echo 'Set both LIDAR_CONFIG and LIDAR_CHECKPOINT to matching trained LiDAR-only model files.' >&2
    exit 2
  fi
  branches=(A B C D)
  lidar_args=(--lidar-config "$LIDAR_CONFIG" --lidar-checkpoint "$LIDAR_CHECKPOINT")
fi
# Match the existing CARperception environment for Torch/MMCV before starting.
PYTHONPATH="$src${PYTHONPATH:+:$PYTHONPATH}" "$gpu_python" "$pilot/run_bev.py" \
  --manifest "$events" --ann-file "$out_dir/infos.pkl" --dataroot "$data_root" \
  --config "$cfg" --checkpoint "$ckpt" --branches "${branches[@]}" "${lidar_args[@]}" \
  --level "${PILOT_LEVEL:-black}" --history-motion "${PILOT_MOTION:-ego}" --out-dir "$out_dir"
results=()
for branch in "${branches[@]}"; do
  results+=("--$branch" "$out_dir/$branch/results_nusc.json")
done
"$eval_python" "$pilot/evaluate.py" --manifest "$events" --dataroot "$data_root" \
  "${results[@]}" --out "$out_dir/metrics.json"
