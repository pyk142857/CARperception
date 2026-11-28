"""Create a small MIT BEVFusion test index for a selected nuScenes replay."""

import argparse
import json
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np


CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def rigid(rotation, translation):
    from pyquaternion import Quaternion

    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = Quaternion(rotation).rotation_matrix
    m[:3, 3] = translation
    return m


def sensor(nusc, sample, name, root):
    sd = nusc.get("sample_data", sample["data"][name])
    calibration = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    path = root / sd["filename"]
    if not path.is_file():
        raise FileNotFoundError(f"{sample['token']} {name}: {path}")
    sensor_to_global = (rigid(pose["rotation"], pose["translation"])
                        @ rigid(calibration["rotation"], calibration["translation"]))
    return sd, calibration, pose, sensor_to_global, str(path)


def sample_info(nusc, sample, root):
    lidar, calibration, pose, lidar_to_global, path = sensor(nusc, sample, "LIDAR_TOP", root)
    global_to_lidar = np.linalg.inv(lidar_to_global)
    cams = {}
    for name in CAMERAS:
        sd, c, p, cam_to_global, filename = sensor(nusc, sample, name, root)
        cam_to_lidar = global_to_lidar @ cam_to_global
        cams[name] = {
            "data_path": filename, "type": name, "sample_data_token": sd["token"],
            "sensor2ego_translation": c["translation"], "sensor2ego_rotation": c["rotation"],
            "ego2global_translation": p["translation"], "ego2global_rotation": p["rotation"],
            "sensor2lidar_rotation": cam_to_lidar[:3, :3].copy(),
            "sensor2lidar_translation": cam_to_lidar[:3, 3].copy(),
            "camera_intrinsics": np.asarray(c["camera_intrinsic"], dtype=np.float64),
            "timestamp": sd["timestamp"], "width": sd["width"], "height": sd["height"],
        }
    scene = nusc.get("scene", sample["scene_token"])
    return {
        "token": sample["token"], "timestamp": sample["timestamp"], "cams": cams,
        "lidar_timestamp": lidar["timestamp"], "lidar_path": path, "sweeps": [],
        "lidar2ego_translation": calibration["translation"], "lidar2ego_rotation": calibration["rotation"],
        "ego2global_translation": pose["translation"], "ego2global_rotation": pose["rotation"],
        "location": nusc.get("log", scene["log_token"])["location"],
        # The pinned MIT dataset accesses these keys even in test mode.
        "gt_boxes": np.empty((0, 7), dtype=np.float32), "gt_names": np.empty(0, dtype="<U1"),
        "gt_velocity": np.empty((0, 2), dtype=np.float32), "valid_flag": np.empty(0, dtype=bool),
        "num_lidar_pts": np.empty(0, dtype=np.int32), "num_radar_pts": np.empty(0, dtype=np.int32),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataroot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from nuscenes.nuscenes import NuScenes

    root = args.dataroot.resolve(strict=True)
    manifest = json.loads(args.manifest.read_text())
    nusc = NuScenes(version=manifest["version"], dataroot=str(root), verbose=False)
    infos = []
    for event in manifest["events"]:
        prev = None
        for frame in event["frames"]:
            sample = nusc.get("sample", frame["sample_token"])
            if (sample["scene_token"] != event["scene_token"] or sample["timestamp"] != frame["timestamp"]
                    or (prev is not None and sample["prev"] != prev)):
                raise ValueError(f"Manifest does not match scene chronology: {sample['token']}")
            infos.append(sample_info(nusc, sample, root))
            prev = sample["token"]
    if not infos or len({s["token"] for s in infos}) != len(infos):
        raise ValueError("Manifest must contain distinct replay frames")
    data = {"infos": infos, "metadata": {"version": manifest["version"]}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as file:
        pickle.dump(data, file, protocol=4)
        name = file.name
    os.replace(name, args.out)
    print(f"Wrote {len(infos)} single-sweep samples with six camera calibrations to {args.out}")


if __name__ == "__main__":
    main()
