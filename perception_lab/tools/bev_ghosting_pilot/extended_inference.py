"""Export genuine camera-faulted BEVFusion predictions on the entire mini_val replay.

Run in the host R50/MMCV CUDA environment. --input-audit-only uses the devkit
and Pillow on CPU, writes raw input coverage only, and never emits predictions.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
from uuid import uuid4

import numpy as np

from front_dropout import inject_front
from make_infos import sample_info
from run_bev import (assemble, as_mit_bottom_box, build_detector, check_same_prediction,
                     dataset_for, detect_from_bev, lidar_pose, read_cfg, sensor_times)


def mini_manifest(nusc):
    from nuscenes.utils.splits import create_splits_scenes

    names = set(create_splits_scenes()["mini_val"])
    scenes = sorted((s for s in nusc.scene if s["name"] in names), key=lambda s: s["name"])
    if len(scenes) != len(names):
        raise ValueError("The data root lacks some official mini_val scenes")
    events, tails = [], {}
    for scene in scenes:
        rows = []
        token = scene["first_sample_token"]
        while token:
            sample = nusc.get("sample", token)
            if sample["scene_token"] != scene["token"]:
                raise ValueError("Sample chain crosses a scene boundary")
            if rows and (sample["prev"] != rows[-1]["sample_token"] or
                         sample["timestamp"] <= rows[-1]["timestamp"]):
                raise ValueError("Sample chain is unordered")
            rows.append(dict(sample_token=token, timestamp=sample["timestamp"]))
            token = sample["next"]
        if len(rows) != scene["nbr_samples"]:
            raise ValueError("Scene has an incomplete sample chain")
        end = len(rows) // 4 * 4
        tails[scene["name"]] = [r["sample_token"] for r in rows[end:]]
        for i in range(0, end, 4):
            frames = [dict(row, step=j, phase="blind" if j else "clean")
                      for j, row in enumerate(rows[i:i+4])]
            events.append(dict(scene_token=scene["token"], scene_name=scene["name"], frames=frames))
    return dict(version="v1.0-mini", split="mini_val", protocol="one_clean_three_blind_v1",
                events=events, discarded_trailing_samples=tails)


def index_frames(manifest):
    frames = {}
    for event in manifest["events"]:
        anchor = event["frames"][0]["sample_token"]
        for frame in event["frames"]:
            token = frame["sample_token"]
            if token in frames:
                raise ValueError("Duplicate token in fault schedule: " + token)
            frames[token] = dict(scene_token=event["scene_token"], anchor_token=anchor,
                                 step=frame["step"], phase=frame["phase"])
    return frames


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = stream.name
        try:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        except Exception:
            os.unlink(tmp)
            raise
    os.replace(tmp, path)


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for data in iter(lambda: stream.read(2**20), b""):
            digest.update(data)
    return digest.hexdigest()


def camera_audit(info, phase):
    from PIL import Image

    images = []
    for cam in info["cams"].values():
        with Image.open(cam["data_path"]) as image:
            images.append(image.convert("RGB"))
    before = [hashlib.sha256(image.tobytes()).digest() for image in images]
    front = list(info["cams"]).index("CAM_FRONT")
    inject_front(images, front, phase, "black")
    for i, image in enumerate(images):
        if i == front and phase == "blind":
            if image.getextrema() != ((0, 0), (0, 0), (0, 0)):
                raise ValueError("Front camera is not black")
        elif hashlib.sha256(image.tobytes()).digest() != before[i]:
            raise ValueError("An unaffected image changed")
    return len(images)


def oldest_observation(info, phase):
    lidar_us, cams = sensor_times(info)
    timestamps = [lidar_us] + [x["timestamp"] for x in info["sweeps"]]
    timestamps.extend(t for k, t in cams.items() if phase == "clean" or k != "CAM_FRONT")
    return int(min(timestamps))


def gate_points(raw):
    """Hold out evaluation rings only from the geometry branch."""
    if raw.ndim != 2 or raw.shape[1] != 5:
        raise ValueError("Expected native nuScenes x,y,z,intensity,ring records")
    rings = raw[:, 4]
    if (not np.isfinite(rings).all() or np.any(rings != np.floor(rings))
            or np.any(rings < 0) or np.any(rings > 31)):
        raise ValueError("Expected integer rings from 0 to 31 in native column five")
    return raw[rings.astype(np.int32) % 4 != 0]


def feed_history(model, ds, args, cfg, idx, info, frame, anchor, history, first):
    from extended_features import capture_baseline, source_proposals

    token, phase = frame["sample_token"], frame["phase"]
    batch, projection, width = assemble(ds, idx[token], info, phase, args, preserve_sweeps=True)
    native, current = capture_baseline(model, batch)
    if first:
        check_same_prediction(native, detect_from_bev(model, current, batch["metas"]))
    baseline = as_mit_bottom_box(native, args.fusion_center_mode)
    tracks = source_proposals(baseline, ds.CLASSES, history.score_floor)
    pts = np.fromfile(info["lidar_path"], dtype="<f4").reshape(-1, 5)
    available = gate_points(pts)
    c, d, trace = history.step(
        event_id=anchor, step=frame["step"], token=token, timestamp_us=info["timestamp"],
        lidar_us=info["lidar_timestamp"], oldest_raw_us=oldest_observation(info, phase),
        pose=lidar_pose(info), feature=current, proposals=tracks, points=available,
        point_range=cfg.point_cloud_range, projection=projection, width=width,
    )
    trace.update(sample_token=token, anchor_token=anchor, step=frame["step"], phase=phase,
                 detector_current_returns=len(pts), admissible_gate_returns=len(available))
    memo = {id(current): baseline}
    branches = {}
    for key, feature in (("current", current), ("velocity", c), ("velocity_soft", d)):
        if id(feature) not in memo:
            prediction = detect_from_bev(model, feature, batch["metas"])
            memo[id(feature)] = as_mit_bottom_box(prediction, args.fusion_center_mode)
        branches[key] = memo[id(feature)]
    return branches, trace


def run(args):
    from nuscenes.nuscenes import NuScenes
    from sweep_fault import SweepSectorFault, build_sweep_history

    if not args.input_audit_only:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("The native BEVFusion point/voxel kernels require a CUDA device")
        torch.cuda.set_device(args.device)
        for path in [args.checkpoint, args.config]:
            if not path or not Path(path).is_file():
                raise FileNotFoundError("Missing host R50 config or checkpoint: " + str(path))

    root = args.dataroot.resolve(strict=True)
    nusc = NuScenes(version="v1.0-mini", dataroot=str(root), verbose=False)
    manifest = mini_manifest(nusc)
    frames = index_frames(manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="extended_bev_", dir=args.out_dir) as staging:
        staging = Path(staging)
        fault = SweepSectorFault(nusc, root, staging, half_angle_deg=args.sector_half_deg)
        infos = {}
        for token in frames:
            info = sample_info(nusc, nusc.get("sample", token), root)
            info["sweeps"] = build_sweep_history(nusc, token, root, count=args.sweeps)
            infos[token] = info
        if not args.input_audit_only:
            from extended_features import FeatureHistory
            args.ann_file = staging / "infos.pkl"
            with args.ann_file.open("wb") as handle:
                pickle.dump({"metadata": {"version": manifest["version"]}, "infos": list(infos.values())}, handle)
            cfg = read_cfg(str(args.config))
            resolved_cfg_hash = hashlib.sha256(json.dumps(cfg._cfg_dict, sort_keys=True).encode()).hexdigest()
            ds = dataset_for(cfg, args, manifest, sweep_count=args.sweeps)
            idx = {v["token"]: j for j, v in enumerate(ds.data_infos)}
            model = build_detector(cfg, str(args.checkpoint), ("camera", "lidar"), ds.CLASSES, args.device, args.precision)
            history = FeatureHistory(horizon_s=args.history_s, half_life_s=args.half_life_s, score_floor=.2)
            detections = {k: [] for k in ("current", "velocity", "velocity_soft")}
            ordered = []
        raw_checks, feature_rows = [], []
        for event in manifest["events"]:
            onset = infos[event["frames"][1]["sample_token"]]["lidar_timestamp"]
            for frame in event["frames"]:
                token, phase = frame["sample_token"], frame["phase"]
                info = infos[token]
                audit = None
                if args.condition == "front-black-sector" and phase == "blind":
                    info, audit = fault.apply(info, fault_start_us=onset)
                row = dict(sample_token=token, phase=phase, lidar_timestamp_us=info["lidar_timestamp"],
                           num_sweeps=len(info["sweeps"]), sector_audit=audit)
                if args.input_audit_only:
                    for file in [info["lidar_path"]] + [v["data_path"] for v in info["sweeps"]]:
                        size = Path(file).stat().st_size
                        if size % 20:
                            raise ValueError("Invalid nuScenes float32-by-5 LiDAR file: " + str(file))
                    row["camera_images_verified"] = camera_audit(info, phase)
                else:
                    with torch.inference_mode() if hasattr(torch, "inference_mode") else torch.no_grad():
                        outputs, feature_trace = feed_history(model, ds, args, cfg, idx, info, frame,
                                                             event["frames"][0]["sample_token"], history,
                                                             first=not ordered)
                    for branch, det in outputs.items():
                        detections[branch].append(det)
                    feature_rows.append(feature_trace)
                    ordered.append(info)
                raw_checks.append(row)
        provenance = dict(protocol=manifest["protocol"], version=manifest["version"], condition=args.condition,
                          event_frames=frames, sector_half_deg=args.sector_half_deg, sector_axis="ego_forward",
                          sweeps=args.sweeps, source="input_audit" if args.input_audit_only else "BEVFusion_native_forward",
                          gate_lidar_rings="ring % 4 != 0; detector retains all available rings",
                          frames=len(frames), discarded_trailing_samples=manifest["discarded_trailing_samples"])
        if not args.input_audit_only:
            subset = copy.copy(ds)
            subset.data_infos = ordered
            subset.modality = dict(use_camera=True, use_lidar=True, use_radar=False, use_map=False, use_external=False)
            provenance.update(run_id=uuid4().hex, config_sha256=file_digest(args.config),
                              resolved_config_sha256=resolved_cfg_hash, checkpoint_sha256=file_digest(args.checkpoint),
                              gpu=torch.cuda.get_device_name(args.device), precision=args.precision,
                              fusion_center_mode=args.fusion_center_mode, horizon_s=args.history_s,
                              half_life_s=args.half_life_s)
            paths = {"current": args.out_dir, "velocity": args.out_dir/"motion_feature",
                     "velocity_soft": args.out_dir/"soft_feature"}
            for branch, branch_outputs in detections.items():
                output = Path(subset._format_bbox(branch_outputs, str(staging / branch)))
                data = json.loads(output.read_bytes())
                if set(data["results"]) != set(frames):
                    raise RuntimeError("Exported sample tokens differ from the inference schedule")
                data["replay"] = dict(provenance, branch=branch)
                paths[branch].mkdir(exist_ok=True)
                atomic_json(paths[branch] / "results_nusc.json", data)
            atomic_json(args.out_dir / "feature_history.json", dict(replay=provenance, frames=feature_rows))
        atomic_json(args.out_dir / "manifest.json", manifest)
        name = "input_audit.json" if args.input_audit_only else "inference_inputs.json"
        atomic_json(args.out_dir / name, {"replay": provenance, "frames": raw_checks})
    print(f"{provenance['source']}: {len(manifest['events'])} windows, {len(frames)} frames, {args.out_dir}")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataroot", type=Path, required=True)
    p.add_argument("--condition", choices=["front-black", "front-black-sector"], required=True)
    p.add_argument("--out-dir", type=Path, required=True, help="Separate directory for each condition")
    p.add_argument("--sweeps", type=int, choices=range(10), default=9, help="Historical physical LiDAR scans (0 to 9)")
    p.add_argument("--sector-half-deg", type=float, default=30.)
    p.add_argument("--history-s", type=float, choices=[1.5, 2.0], default=2.0)
    p.add_argument("--half-life-s", type=float, default=2.)
    p.add_argument("--config", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    p.add_argument("--fusion-center-mode", choices=["native-center", "native-bottom"], default="native-center")
    p.add_argument("--input-audit-only", action="store_true")
    args = p.parse_args()
    args.level = "black"
    return args


if __name__ == "__main__":
    run(arguments())
