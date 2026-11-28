"""Single-sweep, batch-one replay on MIT BEVFusion's native PyTorch detection path.

Run inside the BEVFusion environment with its repository on PYTHONPATH. Prediction
JSONs use the checkout's own nuScenes converter. No repaired feature is cached.
"""
import argparse
import copy
import json
from pathlib import Path
import re

import numpy as np


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--ann-file", required=True, type=Path, help="MIT-format validation infos matching the manifest version")
    p.add_argument("--dataroot", required=True, type=Path)
    p.add_argument("--config", required=True, help="MIT fusion detector YAML")
    p.add_argument("--checkpoint", required=True, help="Matching fully trained fusion checkpoint")
    p.add_argument("--lidar-config", help="MIT config for independently trained LiDAR-only detector")
    p.add_argument("--lidar-checkpoint")
    p.add_argument("--branches", nargs="+", choices=list("ABCD"), default=list("ABCD"))
    p.add_argument("--history-motion", choices=["ego", "velocity"], default="ego",
                   help="In velocity mode, advect local feature footprints from prior B detections. Use a separate output directory.")
    p.add_argument("--level", choices=["black", "white"], required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    p.add_argument("--fusion-center-mode", choices=["native-center", "native-bottom"], default="native-center",
                   help="NVIDIA R50 in CARperception uses native-center; original MIT checkpoints use native-bottom.")
    p.add_argument("--lidar-center-mode", choices=["native-center", "native-bottom"], default="native-bottom",
                   help="Choose separately for the LiDAR-only checkpoint.")
    p.add_argument("--min-history-score", type=float, default=0.1, help="Minimum B candidate score for ray checks")
    args = p.parse_args()
    if "A" in args.branches and not (args.lidar_config and args.lidar_checkpoint):
        p.error("A requires --lidar-config and --lidar-checkpoint")
    if not 0 <= args.min_history_score <= 1:
        p.error("--min-history-score must be in [0,1]")
    return args


def read_cfg(path):
    from mmcv import Config
    from torchpack.utils.config import configs
    from mmdet3d.utils import recursive_eval

    # torchpack configs is global. A must not inherit B's camera encoder.
    configs.clear()
    configs.load(path, recursive=True)
    return Config(recursive_eval(copy.deepcopy(configs)), filename=path)


def sensor_path(root, saved):
    path = Path(saved)
    if path.is_file():
        return str(path)
    if "samples" not in path.parts:
        raise FileNotFoundError(path)
    local = root.joinpath(*path.parts[path.parts.index("samples"):])
    if not local.is_file():
        raise FileNotFoundError(local)
    return str(local)


def sensor_times(info):
    # The official nuScenes filenames include the sample_data sensor timestamp.
    def time_from_path(path):
        match = re.search(r"__(\d{13,17})\.", Path(path).name)
        if not match:
            raise ValueError("Missing physical sensor timestamp for " + str(path))
        return int(match.group(1))
    lidar = info.get("lidar_timestamp")
    if lidar is None:
        lidar = time_from_path(info["lidar_path"])
    cams = {k: int(v["timestamp"]) if v.get("timestamp") is not None else time_from_path(v["data_path"])
            for k, v in info["cams"].items()}
    return int(lidar), cams


def dataset_for(cfg, args, manifest, sweep_count=0):
    from mmdet3d.datasets import build_dataset

    spec = copy.deepcopy(cfg.data.test)
    spec.update(ann_file=str(args.ann_file), dataset_root=str(args.dataroot), test_mode=True)
    spec.pop("samples_per_gpu", None)
    # Only camera and LiDAR are used by this detector. Keep the official
    # test image geometry, normalization, point loading and format/collect steps.
    keep = []
    for op in spec.pipeline:
        kind = op.type
        if kind in ("LoadAnnotations3D", "LoadBEVSegmentation", "LoadRadarPointsMultiSweeps"):
            continue
        if kind == "LoadPointsFromMultiSweeps":
            op.sweeps_num = sweep_count
            if not sweep_count:
                op.pad_empty_sweeps = False
            op.test_mode = True
        if kind == "DefaultFormatBundle3D":
            op.with_gt = False
            op.with_label = False
        if kind == "Collect3D":
            op["keys"] = [k for k in op["keys"] if k in ("img", "points")]
        if kind not in {"LoadMultiViewImageFromFiles", "LoadPointsFromFile", "LoadPointsFromMultiSweeps",
                        "ImageAug3D", "GlobalRotScaleTrans", "PointsRangeFilter", "ImageNormalize",
                        "DefaultFormatBundle3D", "Collect3D", "GTDepth"}:
            raise ValueError("Unsupported evaluation transform " + kind)
        if op.get("is_train") or op.get("load_augmented"):
            raise ValueError("Stochastic or pre-augmented features are unsupported")
        keep.append(op)
    spec.pipeline = keep
    ds = build_dataset(spec)
    if ds.version != manifest["version"]:
        raise ValueError(f"Manifest {manifest['version']} vs infos {ds.version}")
    ds.get_ann_info = lambda index: {}  # upstream get_data_info unconditionally calls this
    return ds


def build_detector(cfg, checkpoint, encoders, classes, device, precision):
    from mmdet3d.models import build_model
    from mmcv.runner import load_checkpoint, wrap_fp16_model

    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    if "camera" in encoders:
        bb = cfg.model.encoders.camera.backbone
        # The full detector checkpoint restores the backbone; skip ImageNet downloads.
        bb.init_cfg = None
        if "pretrained" in bb:
            bb.pretrained = None
    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    if set(model.encoders.keys()) != set(encoders) or set(model.heads.keys()) != {"object"}:
        raise ValueError("Select the matching camera+lidar / lidar-only object detector config")
    if precision == "fp16":
        wrap_fp16_model(model)
    ckpt = load_checkpoint(model, checkpoint, map_location="cpu", strict=True)
    model.CLASSES = ckpt.get("meta", {}).get("CLASSES", classes)
    if tuple(model.CLASSES) != tuple(classes):
        raise ValueError("Dataset and checkpoint class orders differ")
    return model.cuda(device).eval()


def assemble(ds, idx, info, phase, args, preserve_sweeps=False):
    from mmcv.parallel import collate, scatter
    from front_dropout import inject_front

    # The pinned and current MIT readers use different keys for the same K.
    for camera in info["cams"].values():
        key = "camera_intrinsics" if "camera_intrinsics" in camera else "cam_intrinsic"
        camera.setdefault("cam_intrinsic", camera[key])
        camera.setdefault("camera_intrinsics", camera[key])
    d = ds.get_data_info(idx)
    d.pop("ann_info", None)
    d.pop("radar", None)
    # The extended run can substitute *raw* sector-filtered paths here before
    # any MIT point loader merges sweeps or the detector voxelizes the points.
    d["lidar_path"] = sensor_path(args.dataroot, info["lidar_path"])
    d["sweeps"] = info["sweeps"] if preserve_sweeps else []
    d["image_paths"] = [sensor_path(args.dataroot, p) for p in d["image_paths"]]
    front = list(info["cams"]).index("CAM_FRONT")
    ds.pre_pipeline(d)
    raw_projection = d["lidar2image"][front].copy()
    width = None
    for op in ds.pipeline.transforms:
        d = op(d)
        if type(op).__name__ == "LoadMultiViewImageFromFiles":
            im = d["img"][front]
            width = im.width
            inject_front(d["img"], front, phase, args.level)
    if width is None:
        raise RuntimeError("Missing camera loader")
    batch = scatter(collate([d], samples_per_gpu=1), [args.device])[0]
    if "gt" in batch or any(k.startswith("gt_") for k in batch):
        raise ValueError("Ground truth found in the inference batch")
    import torch
    if not torch.allclose(batch["lidar_aug_matrix"][0].float(), torch.eye(4, device=batch["img"].device)):
        raise ValueError("Only identity test-time LiDAR augmentation is supported")
    return batch, raw_projection, width


def lidar_pose(info):
    from pyquaternion import Quaternion

    def matrix(prefix):
        t = np.eye(4)
        t[:3, :3] = Quaternion(info[prefix + "_rotation"]).rotation_matrix
        t[:3, 3] = info[prefix + "_translation"]
        return t
    return matrix("ego2global") @ matrix("lidar2ego")


def footprint_owners(x, y, boxes, scores):
    """Highest score owns an overlap; original proposal order breaks score ties."""
    owner = np.full(x.shape, -1, dtype=np.int32)
    for i in np.argsort(-scores, kind="stable"):
        box = boxes[i]
        c, s = np.cos(box[6]), np.sin(box[6])
        dx, dy = x - box[0], y - box[1]
        inside = ((np.abs(c * dx + s * dy) <= box[3] / 2)
                  & (np.abs(-s * dx + c * dy) <= box[4] / 2))
        owner[(owner < 0) & inside] = i
    return owner


def support_geometry(feature, point_range, previous_to_current, projection, width, motion=None):
    """Warp B,C,X,Y, projecting z=0 cell centers onto the previous LiDAR plane."""
    import torch
    import torch.nn.functional as F

    _, _, nx, ny = feature.shape
    xmin, ymin, _, xmax, ymax, _ = map(float, point_range)
    dx, dy = (xmax - xmin) / nx, (ymax - ymin) / ny
    xc = xmin + (np.arange(nx) + 0.5) * dx
    yc = ymin + (np.arange(ny) + 0.5) * dy
    x, y = np.meshgrid(xc, yc, indexing="ij")
    coords = np.stack([x, y, np.zeros_like(x), np.ones_like(x)], axis=-1)
    source = coords.copy()
    usable = np.ones(x.shape, dtype=bool)
    if motion is not None:
        before, after, scores = motion
        starts = footprint_owners(x, y, before, scores)
        ends = footprint_owners(x, y, after, scores)
        # If an old object leaves a cell and no predicted object moves in,
        # refuse all historical content in that cell. Keep the live features.
        usable = (starts < 0) | (ends >= 0)
        moving = ends >= 0
        displacement = after[:, :2] - before[:, :2]
        source[moving, :2] -= displacement[ends[moving]]
        source_owner = footprint_owners(source[..., 0], source[..., 1], before, scores)
        # Guard source collisions as well as destination collisions.
        usable[moving] &= source_owner[moving] == ends[moving]
    prev = source @ np.linalg.inv(previous_to_current).T
    # For grid_sample, normalized x addresses tensor width Y; y addresses height X.
    sample_grid = np.stack([2 * (prev[..., 1] - ymin) / (ymax - ymin) - 1,
                            2 * (prev[..., 0] - xmin) / (xmax - xmin) - 1], axis=-1)
    grid = torch.as_tensor(sample_grid, dtype=torch.float32, device=feature.device)[None]
    warped = F.grid_sample(feature.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    valid = ((prev[..., 0] >= xc[0] - 1e-7) & (prev[..., 0] <= xc[-1] + 1e-7)
             & (prev[..., 1] >= yc[0] - 1e-7) & (prev[..., 1] <= yc[-1] + 1e-7))
    pix = coords @ projection.T
    # Azimuthal CAM_FRONT sector at the LiDAR reference plane, no GT boxes.
    sector = (pix[..., 2] > 0) & (pix[..., 0] >= 0) & (pix[..., 0] < width * pix[..., 2])
    return warped.to(feature.dtype), usable & valid & sector, xc, yc


def as_mit_bottom_box(detection, mode):
    """Give the unmodified MIT formatter the bottom-center box convention it expects."""
    if mode == "native-bottom":
        return detection
    boxes = detection["boxes_3d"].clone()
    boxes.tensor[:, 2] -= boxes.tensor[:, 5] * 0.5
    return dict(detection, boxes_3d=boxes)


def check_same_prediction(host, replayed):
    import torch
    if not torch.equal(host["labels_3d"], replayed["labels_3d"]):
        raise RuntimeError("Native decoder consistency check failed for labels")
    for left, right in ((host["scores_3d"], replayed["scores_3d"]),
                        (host["boxes_3d"].tensor, replayed["boxes_3d"].tensor)):
        if left.shape != right.shape or not torch.allclose(left, right, rtol=1e-4, atol=1e-4):
            raise RuntimeError("Unmodified captured BEV does not reproduce the host output")


def blend_history(current, history, mask):
    import torch
    region = torch.as_tensor(mask, device=current.device)[None, None]
    return torch.where(region, current * 0.5 + history * 0.5, current)


def history_proposals(detection, previous_to_current, score_floor):
    from mmdet3d.datasets.nuscenes_dataset import output_to_nusc_box

    rows, velocities, scores = [], [], []
    R = previous_to_current[:3, :3]
    for box in output_to_nusc_box(detection):
        if box.score < score_floor:
            continue
        center = R @ box.center + previous_to_current[:3, 3]
        # nuScenes wlh is width,length,height and its local longitudinal axis is x.
        heading = R @ box.orientation.rotation_matrix[:, 0]
        rows.append([*center, box.wlh[1], box.wlh[0], box.wlh[2], np.arctan2(heading[1], heading[0])])
        v = np.asarray(box.velocity, dtype=float)
        velocity = (R @ v)[:2] if v.shape == (3,) and np.isfinite(v).all() else np.zeros(2)
        velocities.append(velocity)
        scores.append(box.score)
    return (np.asarray(rows, dtype=float).reshape(-1, 7), np.asarray(velocities, dtype=float).reshape(-1, 2),
            np.asarray(scores, dtype=float))


def detect_from_bev(model, x, metas):
    head = model.heads["object"]
    encoded = model.decoder["neck"](model.decoder["backbone"](x))
    boxes, scores, labels = head.get_bboxes(head(encoded, metas), metas)[0]
    return dict(boxes_3d=boxes.to("cpu"), scores_3d=scores.cpu(), labels_3d=labels.cpu())


def replay(args):
    import torch
    from ray_verify import history_veto_mask, verify_history_boxes

    torch.cuda.set_device(args.device)
    manifest = json.loads(args.manifest.read_text())
    cfg = read_cfg(args.config)
    ds = dataset_for(cfg, args, manifest)
    indices = {item["token"]: i for i, item in enumerate(ds.data_infos)}
    model = build_detector(cfg, args.checkpoint, ("camera", "lidar"), ds.CLASSES, args.device, args.precision)
    lidar = None
    lidar_ds = None
    if "A" in args.branches:
        lidar_cfg = read_cfg(args.lidar_config)
        # Each detector keeps its checkpoint's own point preparation. Voxel size
        # belongs inside the model and does not affect whether a batch is shared.
        if any(lidar_cfg.get(k) != cfg.get(k) for k in ("point_cloud_range", "use_dim", "load_dim", "reduce_beams")):
            lidar_cfg.data.test.modality.use_camera = True  # only to construct the shared host call signature
            lidar_ds = dataset_for(lidar_cfg, args, manifest)
            lidar_indices = {item["token"]: i for i, item in enumerate(lidar_ds.data_infos)}
        lidar = build_detector(lidar_cfg, args.lidar_checkpoint, ("lidar",), ds.CLASSES, args.device, args.precision)

    trace, ordered_infos = [], []
    outputs = {k: [] for k in args.branches}
    used = set()
    with torch.no_grad():
        for event in manifest["events"]:
            previous = None
            for frame in event["frames"]:
                token = frame["sample_token"]
                if token in used:
                    raise ValueError("Repeated sample token: " + token)
                used.add(token)
                idx = indices[token]
                info = ds.data_infos[idx]
                if int(info["timestamp"]) != int(frame["timestamp"]):
                    raise ValueError(f"Timestamp disagreement for {token}")
                batch, projection, width = assemble(ds, idx, info, frame["phase"], args)
                t_lidar, t_cameras = sensor_times(info)
                capture = []
                def capture_bev(module, inputs):
                    # Snapshot before any downstream in-place operation.
                    capture.append(inputs[0].detach().clone())
                handle = model.decoder["backbone"].register_forward_pre_hook(capture_bev)
                try:
                    baseline = model(**batch)[0]
                finally:
                    handle.remove()
                if len(capture) != 1:
                    raise RuntimeError("Unexpected decoder input count")
                raw = capture[0]
                if not trace and any(branch in outputs for branch in ("C", "D")):
                    check_same_prediction(baseline, detect_from_bev(model, raw, batch["metas"]))
                baseline = as_mit_bottom_box(baseline, args.fusion_center_mode)
                found = {"B": baseline, "C": baseline, "D": baseline}
                if lidar is not None:
                    lidar_batch = batch
                    if lidar_ds is not None:
                        lidar_index = lidar_indices[token]
                        lidar_batch, _, _ = assemble(lidar_ds, lidar_index, lidar_ds.data_infos[lidar_index],
                                                     frame["phase"], args)
                    found["A"] = as_mit_bottom_box(lidar(**lidar_batch)[0], args.lidar_center_mode)
                    del lidar_batch
                now_pose = lidar_pose(info)
                row = dict(scene_name=event["scene_name"], sample_token=token, step=frame["step"],
                           phase=frame["phase"], lidar_timestamp=t_lidar, sample_timestamp=frame["timestamp"],
                           front_fill=args.level, history_motion=args.history_motion, precision=args.precision, fusion_center_mode=args.fusion_center_mode,
                           lidar_center_mode=args.lidar_center_mode, history_used=False, fallback_reason="initial_clean",
                           history_mask_cells=0, vetoed_history_cells=0, ray_evidence=[])
                if previous and frame["phase"] == "blind":
                    p = previous
                    sample_age = int(frame["timestamp"]) - p["sample_time"]
                    dt = t_lidar - p["time"]
                    age = t_lidar - p["oldest"]
                    if sample_age <= 0 or dt <= 0 or p["latest"] > t_lidar:
                        raise ValueError("Non-causal, unordered or duplicate input frames")
                    if info.get("prev_token") and info["prev_token"] != p["token"]:
                        raise ValueError("Manifest contains a gap in the sample chain")
                    row.update(previous_token=p["token"], sample_age_us=sample_age, lidar_age_us=dt,
                               oldest_previous_sensor_age_us=age)
                    if max(dt, age, sample_age) > 500000:
                        row["fallback_reason"] = "physical_or_keyframe_age_over_500ms"
                    elif any(k in outputs for k in ("C", "D")):
                        transform = np.linalg.solve(now_pose, p["pose"])
                        motion = None
                        if args.history_motion == "velocity" or "D" in outputs:
                            before, velocity, scores = history_proposals(p["det"], transform, args.min_history_score)
                            boxes = before.copy()
                            if args.history_motion == "velocity":
                                boxes[:, :2] += velocity * (dt / 1e6)
                                motion = (before, boxes, scores)
                        warp, mask, xc, yc = support_geometry(p["raw"], cfg.point_cloud_range, transform,
                                                             projection, width, motion=motion)
                        if "C" in outputs:
                            found["C"] = as_mit_bottom_box(detect_from_bev(model, blend_history(raw, warp, mask), batch["metas"]),
                                                          args.fusion_center_mode)
                        row.update(history_used=bool(mask.any()), history_mask_cells=int(mask.sum()),
                                   fallback_reason=None)
                        if "D" in outputs:
                            pts = np.fromfile(sensor_path(args.dataroot, info["lidar_path"]), dtype=np.float32).reshape(-1, 5)
                            decisions = verify_history_boxes(pts, boxes)
                            veto = history_veto_mask(boxes, decisions, xc, yc)
                            affected = veto & mask
                            row["vetoed_history_cells"] = int(affected.sum())
                            row["ray_evidence"] = [
                                dict(box_current_lidar=b.tolist(), prior_ego_warped_box=before[i].tolist(),
                                     prior_velocity_current_xy=velocity[i].tolist(), score=float(scores[i]), **r)
                                for i, (b, r) in enumerate(zip(boxes, decisions))]

                            found["D"] = (found["C"] if "C" in outputs and not affected.any()
                                          else as_mit_bottom_box(detect_from_bev(model, blend_history(raw, warp, mask & ~veto),
                                                                                batch["metas"]), args.fusion_center_mode))
                # B is cached even when the current front is already blind. D/C never enter the buffer.
                # A blacked-out or whitened frame supplies no historical camera evidence from that view.
                used_times = [t_lidar] + [ts for camera, ts in t_cameras.items()
                                          if frame["phase"] == "clean" or camera != "CAM_FRONT"]
                previous = dict(token=token, raw=raw, det=baseline, pose=now_pose, time=t_lidar,
                                sample_time=int(frame["timestamp"]), oldest=min(used_times), latest=max(used_times))
                for branch in outputs:
                    outputs[branch].append(found[branch])
                ordered_infos.append(info)
                trace.append(row)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for branch, detections in outputs.items():
        subset = copy.copy(ds)
        subset.data_infos = ordered_infos
        subset.modality = dict(use_camera=branch != "A", use_lidar=True, use_radar=False,
                               use_map=False, use_external=False)
        subset._format_bbox(detections, str(args.out_dir / branch))
    log = args.out_dir / "replay.jsonl"
    log.write_text("".join(json.dumps(item, allow_nan=False) + "\n" for item in trace))
    retained = sum(bool(row["history_used"]) for row in trace)
    blind = sum(row["phase"] == "blind" for row in trace)
    print(f"History admitted in {retained}/{blind} blind frames. Evidence log: {log}")


if __name__ == "__main__":
    replay(arguments())
