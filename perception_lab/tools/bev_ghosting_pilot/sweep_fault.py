"""Mask native nuScenes returns before BEVFusion reads or accumulates sweeps.

Angles are relative to vehicle forward at each acquisition, with rays originating
at the LiDAR. On a blind detector call we also exclude any historical return
that would rotate/translate into the masked sector in the current LiDAR frame.
This conservative blind-call input policy covers pre-fault sweeps. The clean
anchor and detector's external history are separate and are never modified.
"""
import os
import tempfile
from pathlib import Path

import numpy as np


def _rotation(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-12:
        raise ValueError("Expected a nonzero finite nuScenes wxyz quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def _in_sector(xyz, rotation, half_angle_deg):
    if not 0 < half_angle_deg < 180:
        raise ValueError("half_angle_deg must lie between 0 and 180")
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] < 3 or not np.isfinite(xyz[:, :3]).all():
        raise ValueError("Expected finite [N,3+] LiDAR returns")
    # A raw return encodes a direction *from the sensor*; do not translate it
    # to the vehicle center when deciding its acquisition azimuth.
    vehicle_xy = xyz[:, :3] @ _rotation(rotation)[:2].T
    angle = np.arctan2(vehicle_xy[:, 1], vehicle_xy[:, 0])
    return np.abs(angle) <= np.deg2rad(half_angle_deg) + 1e-12


def filter_sector(points, sensor_to_ego_rotation, half_angle_deg=30.0):
    """Return current-sweep raw features outside the inclusive failed wedge."""
    points = np.asarray(points)
    return points[~_in_sector(points, sensor_to_ego_rotation, half_angle_deg)]


def _metadata(nusc, sample_token):
    sample = nusc.get("sample", sample_token)
    return sample, nusc.get("sample_data", sample["data"]["LIDAR_TOP"])


def _calib(nusc, sd):
    return nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])


def _sensor_to_world(nusc, sd):
    def pose(row):
        matrix = np.eye(4)
        matrix[:3, :3] = _rotation(row["rotation"])
        matrix[:3, 3] = row["translation"]
        return matrix
    return pose(nusc.get("ego_pose", sd["ego_pose_token"])) @ pose(_calib(nusc, sd))


def _lookup_path(root, sd):
    path = (root / sd["filename"]).resolve(strict=True)
    if root not in path.parents:
        raise ValueError("LiDAR source outside dataset root")
    return path


def build_sweep_history(nusc, sample_token, dataroot, count=9):
    """Most recent recorded predecessors, in the upstream MIT info convention."""
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    root = Path(dataroot).resolve(strict=True)
    sample, current = _metadata(nusc, sample_token)
    world_to_current = np.linalg.inv(_sensor_to_world(nusc, current))
    sweeps = []
    last = current
    while len(sweeps) < count and last["prev"]:
        previous = nusc.get("sample_data", last["prev"])
        if previous["timestamp"] >= last["timestamp"]:
            raise ValueError("Nondecreasing timestamp along previous LiDAR chain")
        if nusc.get("sample", previous["sample_token"])["scene_token"] != sample["scene_token"]:
            break
        other_to_current = world_to_current @ _sensor_to_world(nusc, previous)
        sweeps.append({
            "data_path": str(_lookup_path(root, previous)),
            "timestamp": previous["timestamp"], "type": "lidar",
            "sample_data_token": previous["token"],
            "sensor2lidar_rotation": other_to_current[:3, :3],
            "sensor2lidar_translation": other_to_current[:3, 3],
        })
        last = previous
    return sweeps


def _read(path):
    if path.stat().st_size % (5 * np.dtype("<f4").itemsize) != 0:
        raise ValueError(f"Invalid nuScenes five-column scan: {path}")
    return np.fromfile(path, dtype="<f4").reshape(-1, 5)


class SweepSectorFault:
    """Retarget a frame's raw input paths to private, filtered point records."""

    def __init__(self, nusc, dataroot, staging_dir, half_angle_deg=30.0):
        self.nusc = nusc
        self.root = Path(dataroot).resolve(strict=True)
        self.stage = Path(staging_dir).resolve()
        # Official source folders and their parents must never become a staging target.
        for name in ("samples", "sweeps"):
            source = self.root / name
            if self.stage == source or source in self.stage.parents or self.stage in source.parents:
                raise ValueError("Choose a staging directory separate from raw sensor data")
        if not 0 < half_angle_deg < 180:
            raise ValueError("half_angle_deg must lie between 0 and 180")
        self.half_angle_deg = float(half_angle_deg)
        self.stage.mkdir(parents=True, exist_ok=True)

    def current_points(self, info, active=True):
        """Only physical current single sweep; never raycast accumulated points."""
        _, sd = _metadata(self.nusc, info["token"])
        points = _read(_lookup_path(self.root, sd))
        if active:
            return filter_sector(points, _calib(self.nusc, sd)["rotation"], self.half_angle_deg)
        return points

    def _stage_scan(self, sd, ref, ref_rotation, to_ref, fault_start_us):
        raw = _lookup_path(self.root, sd)
        points = _read(raw)
        native = _in_sector(points, _calib(self.nusc, sd)["rotation"], self.half_angle_deg)
        drop = native
        if to_ref is not None:
            # Mirror the two float32 writes in LoadPointsFromMultiSweeps.
            ref_xyz = (points[:, :3] @ to_ref[:3, :3].T).astype(points.dtype)
            ref_xyz += to_ref[:3, 3]
            drop = native | _in_sector(ref_xyz, ref_rotation, self.half_angle_deg)
        folder = self.stage / ref["token"]
        folder.mkdir(exist_ok=True)
        target = folder / raw.name
        # Keep raw point records (including rings/intensity) unchanged and atomic.
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            try:
                points[~drop].tofile(tmp)
                tmp.close()
                os.replace(tmp_path, target)
            finally:
                tmp_path.unlink(missing_ok=True)
        audit = {"sample_data_token": sd["token"], "timestamp_us": int(sd["timestamp"]),
                 "pre_fault": sd["timestamp"] < fault_start_us,
                 "raw_points": len(points), "removed_native": int(native.sum()),
                 "removed_extra_current_sector": int(drop.sum() - native.sum()),
                 "kept_points": int((~drop).sum())}
        return str(target), audit

    def apply(self, info, fault_start_us):
        """Apply on an affected reference frame *before* any point-loading op."""
        _, current = _metadata(self.nusc, info["token"])
        if current["timestamp"] < fault_start_us:
            raise ValueError("Clean anchor must stay clean; only apply on an affected frame")
        if Path(info["lidar_path"]).name != Path(current["filename"]).name:
            raise ValueError("Info current file does not match its keyframe sample token")
        ref_rotation = _calib(self.nusc, current)["rotation"]
        out = dict(info)
        out["lidar_path"], current_audit = self._stage_scan(current, current, ref_rotation, None, fault_start_us)
        out["sweeps"] = []
        audit = {"half_angle_deg": self.half_angle_deg, "reference_timestamp_us": current["timestamp"],
                 "fault_start_us": int(fault_start_us), "current": current_audit, "sweeps": []}
        expected = build_sweep_history(self.nusc, info["token"], self.root, len(info["sweeps"]))
        if len(expected) != len(info["sweeps"]):
            raise ValueError("Input history extends outside recorded scene")
        for supplied, actual in zip(info["sweeps"], expected):
            if (Path(supplied["data_path"]).name != Path(actual["data_path"]).name
                    or supplied["timestamp"] != actual["timestamp"]
                    or not np.allclose(supplied["sensor2lidar_rotation"], actual["sensor2lidar_rotation"], atol=1e-5)
                    or not np.allclose(supplied["sensor2lidar_translation"], actual["sensor2lidar_translation"], atol=1e-4)):
                raise ValueError("Input sweep file, timestamp or transform differs from native LiDAR chain")
            sd = self.nusc.get("sample_data", actual["sample_data_token"])
            to_ref = np.eye(4)
            to_ref[:3, :3] = actual["sensor2lidar_rotation"]
            to_ref[:3, 3] = actual["sensor2lidar_translation"]
            path, stats = self._stage_scan(sd, current, ref_rotation, to_ref, fault_start_us)
            out["sweeps"].append(dict(supplied, data_path=path))
            audit["sweeps"].append(stats)
        return out, audit


def audit_mini_val(nusc, root, count=9, half_angle_deg=30.0):
    """Read and recheck staged returns for every complete four-frame mini_val window."""
    from nuscenes.utils.splits import mini_val

    root = Path(root).resolve(strict=True)
    stats = {"protocol": "mini_val disjoint 1-anchor + 3-blind windows; raw-point I/O only",
             "half_angle_deg": half_angle_deg, "max_prior_sweeps": count, "scenes": [],
             "windows": 0, "blind_frames": 0, "load_operations": 0, "pre_fault_loads": 0,
             "raw_returns": 0, "removed_native": 0, "removed_extra_current_sector": 0,
             "kept_returns": 0, "staged_returns_in_current_sector": 0}
    unique_files = set()
    for scene in nusc.scene:
        if scene["name"] not in mini_val:
            continue
        tokens = []
        token = scene['first_sample_token']
        while token:
            tokens.append(token)
            token = nusc.get('sample', token)['next']
        starts = range(0, len(tokens)-3, 4)
        stats["scenes"].append({"scene": scene["name"], "keyframes": len(tokens),
                                "windows": len(starts), "trailing_frames": len(tokens) % 4})
        for start in starts:
            stats["windows"] += 1
            _, first = _metadata(nusc, tokens[start+1])
            for token in tokens[start+1:start+4]:
                _, sd = _metadata(nusc, token)
                history = build_sweep_history(nusc, token, root, count)
                info = {"token": token, "lidar_path": str(_lookup_path(root, sd)), "sweeps": history}
                with tempfile.TemporaryDirectory() as stage:
                    fault = SweepSectorFault(nusc, root, stage, half_angle_deg)
                    masked, audit = fault.apply(info, fault_start_us=first['timestamp'])
                    current = _read(Path(masked['lidar_path']))
                    if not np.array_equal(current, fault.current_points(info)):
                        raise AssertionError("Ray verifier and detector see different current returns")
                    rotation = _calib(nusc, sd)['rotation']
                    for op in [audit['current']] + audit['sweeps']:
                        stats['load_operations'] += 1
                        stats['pre_fault_loads'] += int(op['pre_fault'])
                        unique_files.add(op['sample_data_token'])
                        stats['raw_returns'] += op['raw_points']
                        stats['removed_native'] += op['removed_native']
                        stats['removed_extra_current_sector'] += op['removed_extra_current_sector']
                        stats['kept_returns'] += op['kept_points']
                    count_bad = int(_in_sector(current, rotation, half_angle_deg).sum())
                    for sweep in masked['sweeps']:
                        xyz = _read(Path(sweep['data_path']))[:, :3]
                        # Match upstream float32 point buffers after their transform.
                        aligned = (xyz @ sweep['sensor2lidar_rotation'].T).astype(np.float32)
                        aligned += sweep['sensor2lidar_translation']
                        count_bad += int(_in_sector(aligned, rotation, half_angle_deg).sum())
                    if count_bad:
                        raise AssertionError(f"{count_bad} post-alignment returns re-entered the failed wedge in {token}")
                    stats['staged_returns_in_current_sector'] += count_bad
                    stats['blind_frames'] += 1
    if set(r["scene"] for r in stats["scenes"]) != set(mini_val):
        raise ValueError("Incomplete mini_val scene list")
    stats['unique_physical_scans'] = len(unique_files)
    return stats


if __name__ == '__main__':
    import argparse
    import json
    from nuscenes.nuscenes import NuScenes

    parser = argparse.ArgumentParser(description="Audit native and staged mini_val LiDAR sector masks")
    parser.add_argument("--dataroot", type=Path, required=True)
    parser.add_argument("--sweeps", type=int, default=9)
    parser.add_argument("--half-angle-deg", type=float, default=30.)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    dataset = NuScenes(version='v1.0-mini', dataroot=str(args.dataroot), verbose=False)
    report = audit_mini_val(dataset, args.dataroot, args.sweeps, args.half_angle_deg)
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + '\n')
    print(payload)
