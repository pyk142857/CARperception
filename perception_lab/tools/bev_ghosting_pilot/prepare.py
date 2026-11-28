"""Select a deterministic front-camera blackout pilot using only nuScenes annotations."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np


SPLIT_VERSIONS = {"val": "v1.0-trainval", "mini_val": "v1.0-mini"}


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", required=True, type=Path)
    parser.add_argument("--split", choices=tuple(SPLIT_VERSIONS), default="val")
    parser.add_argument("--out", "--output", required=True, type=Path)
    parser.add_argument("--count", type=int, choices=(2, 3), default=3,
                        help="Requested independent scenes (two are sufficient if only two qualify).")
    parser.add_argument("--scene", nargs="+", help="Restrict selection to these official validation scene names.")
    parser.add_argument("--min-speed", type=float, default=0.5,
                        help="Minimum planar world speed, m/s; measured from consecutive GT centers.")
    parser.add_argument("--min-lateral-speed", type=float, default=0.0,
                        help="Minimum absolute velocity across the front camera, m/s.")
    args = parser.parse_args()
    if not all(math.isfinite(value) and value >= 0 for value in (args.min_speed, args.min_lateral_speed)):
        parser.error("Speed thresholds must be finite and nonnegative.")
    return args


def weather_tags(description):
    return {
        "night": bool(re.search(r"\bnight(?:time)?\b", description, re.I)),
        "rain": bool(re.search(r"\brain(?:y|ing|fall)?\b", description, re.I)),
    }


def scene_samples(nusc, scene):
    samples = []
    sample_token = scene["first_sample_token"]
    while sample_token:
        sample = nusc.get("sample", sample_token)
        samples.append(sample)
        sample_token = sample["next"]
    return samples


class CameraProjection:
    def __init__(self, nusc, token):
        from pyquaternion import Quaternion

        camera = nusc.get("sample_data", token)
        pose = nusc.get("ego_pose", camera["ego_pose_token"])
        calibrated = nusc.get("calibrated_sensor", camera["calibrated_sensor_token"])
        ego_rotation = Quaternion(pose["rotation"]).rotation_matrix
        camera_rotation = Quaternion(calibrated["rotation"]).rotation_matrix
        self.rotation = (ego_rotation @ camera_rotation).T
        self.origin = np.asarray(pose["translation"]) + ego_rotation @ np.asarray(calibrated["translation"])
        self.intrinsic = np.asarray(calibrated["camera_intrinsic"])
        self.width, self.height = camera["width"], camera["height"]

    def contains(self, center):
        point = self.rotation @ (center - self.origin)
        if point[2] <= 0:
            return False
        uvw = self.intrinsic @ point
        u, v = uvw[:2] / uvw[2]
        return 0 <= u < self.width and 0 <= v < self.height


def front_targets(nusc, sample, min_speed, min_lateral_speed):
    """Use GT only for selection; visibility is calibrated image FOV, not per-camera occlusion."""
    from nuscenes.eval.detection.utils import category_to_detection_name
    from nuscenes.utils.geometry_utils import points_in_box

    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    ego_lidar = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
    front = CameraProjection(nusc, sample["data"]["CAM_FRONT"])
    observed = set()
    annotations = [nusc.get("sample_annotation", token) for token in sample["anns"]]
    racks = [nusc.get_box(ann["token"]) for ann in annotations
             if ann["category_name"] == "static_object.bicycle_rack"]
    candidates = []
    for ann in annotations:
        cls = category_to_detection_name(ann["category_name"])
        if cls not in ("pedestrian", "bicycle"):
            continue
        center = np.asarray(ann["translation"], dtype=float)
        distance = float(np.linalg.norm(center[:2] - np.asarray(ego_lidar["translation"][:2])))
        if distance >= 40.0:
            continue
        if not front.contains(center):
            continue
        if ann["num_lidar_pts"] + ann["num_radar_pts"] == 0:
            continue  # Standard nuScenes detection evaluation filters these GT boxes.
        if cls == "bicycle" and any(points_in_box(rack, center[:, None])[0] for rack in racks):
            continue
        observed.add(ann["instance_token"])
        if not ann["prev"]:
            continue
        prev = nusc.get("sample_annotation", ann["prev"])
        if prev["sample_token"] != sample["prev"]:
            continue
        previous_time = nusc.get("sample", prev["sample_token"])["timestamp"]
        dt = (sample["timestamp"] - previous_time) / 1e6
        if dt <= 0:
            continue
        velocity = (center - np.asarray(prev["translation"], dtype=float)) / dt
        velocity[2] = 0.0
        speed = float(np.linalg.norm(velocity[:2]))
        lateral_speed = float((front.rotation @ velocity)[0])
        if speed < min_speed or abs(lateral_speed) < min_lateral_speed:
            continue
        displacement = float(np.linalg.norm(center[:2] - np.asarray(prev["translation"][:2])))
        candidates.append({
            "instance_token": ann["instance_token"],
            "track_annotation_count": nusc.get("instance", ann["instance_token"])["nbr_annotations"],
            "previous_num_lidar_pts": prev["num_lidar_pts"], "num_lidar_pts": ann["num_lidar_pts"],
            "previous_num_radar_pts": prev["num_radar_pts"], "num_radar_pts": ann["num_radar_pts"],
            "visibility_token": ann["visibility_token"], "previous_visibility_token": prev["visibility_token"],
            "class_name": cls, "distance_m": round(distance, 3),
            "speed_mps": round(speed, 3), "front_lateral_speed_mps": round(lateral_speed, 3),
            "previous_keyframe_displacement_m": round(displacement, 3),
            "moved_at_least_2m": displacement >= 2.0,
        })

    return candidates, observed


def capture_times(nusc, sample):
    return {sensor: nusc.get("sample_data", token)["timestamp"]
            for sensor, token in sample["data"].items()
            if sensor == "LIDAR_TOP" or sensor.startswith("CAM_")}


def history_timing(previous_sample, sample, previous_times, current_times, include_previous_front):
    used = {key: value for key, value in previous_times.items()
            if include_previous_front or key != "CAM_FRONT"}
    now = current_times["LIDAR_TOP"]
    oldest_sensor = min(used, key=used.get)
    oldest_age = now - used[oldest_sensor]
    lidar_age = now - used["LIDAR_TOP"]
    sample_age = sample["timestamp"] - previous_sample["timestamp"]
    admitted = (min(lidar_age, sample_age) > 0 and max(used.values()) <= now
                and max(oldest_age, lidar_age, sample_age) <= 500_000)
    return {
        "admitted_500ms": admitted, "oldest_previous_sensor": oldest_sensor,
        "oldest_previous_sensor_age_us": oldest_age, "lidar_age_us": lidar_age,
        "sample_age_us": sample_age, "included_previous_front": include_previous_front,
    }


def earliest_event(nusc, scene, min_speed, min_lateral_speed):
    samples = scene_samples(nusc, scene)
    targets, observed = zip(*(front_targets(nusc, sample, min_speed, min_lateral_speed)
                              for sample in samples))
    count = 0
    first = None
    first_rank = None
    times = [capture_times(nusc, sample) for sample in samples]
    for index in range(len(samples) - 3):
        blind_targets = targets[index + 1:index + 4]
        if not any(blind_targets):
            continue
        count += 1
        large_motion = any(record["moved_at_least_2m"] for records in blind_targets for record in records)
        timing = [history_timing(samples[j-1], samples[j], times[j-1], times[j], step == 1)
                  for step, j in enumerate(range(index + 1, index + 4), 1)]
        admitted_motion = any(t["admitted_500ms"] and records
                              for t, records in zip(timing, blind_targets))
        admitted_large = any(t["admitted_500ms"] and any(r["moved_at_least_2m"] for r in records)
                             for t, records in zip(timing, blind_targets))
        clean_history_motion = timing[0]["admitted_500ms"] and any(
            r["instance_token"] in observed[index] for r in blind_targets[0])
        first_step_motion = timing[0]["admitted_500ms"] and bool(blind_targets[0])
        rank = (admitted_large, clean_history_motion, first_step_motion, admitted_motion, large_motion)
        if first_rank is not None and rank <= first_rank:
            continue
        first_rank = rank
        frames = []
        for step, sample in enumerate(samples[index:index + 4]):
            frames.append({"sample_token": sample["token"], "timestamp": sample["timestamp"],
                           "phase": "blind" if step else "clean", "step": step})
        first = {
            "scene_name": scene["name"], "scene_token": scene["token"],
            "log_token": scene["log_token"], "description": scene["description"],
            "location": nusc.get("log", scene["log_token"])["location"],
            "description_tags": weather_tags(scene["description"]),
            "frames": frames,
            "front_vru_moved_at_least_2m": large_motion,
            "admitted_front_vru_moved_at_least_2m": admitted_large,
            "admitted_front_vru_motion": admitted_motion,
            "first_blind_step_admitted_motion": first_step_motion,
            "first_blind_step_admitted_same_front_instance": clean_history_motion,
            "history_timing_by_blind_step": {str(step): t for step, t in enumerate(timing, 1)},
            "selection_vrus_by_blind_step": {str(step): records for step, records
                                              in enumerate(blind_targets, 1)},
        }
    return first, count


def weather_order(event):
    tags = event["description_tags"]
    return (-int(event["admitted_front_vru_moved_at_least_2m"]),
            -int(event["first_blind_step_admitted_same_front_instance"]),
            -int(event["first_blind_step_admitted_motion"]), -int(event["admitted_front_vru_motion"]),
            -(int(tags["night"]) + int(tags["rain"])), -int(tags["night"]),
            -int(event["front_vru_moved_at_least_2m"]), event["scene_name"])


def add_view_context(nusc, event):
    """Record calibrated FOV overlap for the same GT, without treating it as per-camera visibility GT."""
    contexts = []
    for frame in event["frames"]:
        sample = nusc.get("sample", frame["sample_token"])
        ann = [nusc.get("sample_annotation", token) for token in sample["anns"]]
        centers = {a["instance_token"]: np.asarray(a["translation"]) for a in ann}
        cameras = {key: CameraProjection(nusc, token) for key, token in sample["data"].items()
                   if key.startswith("CAM_")}
        contexts.append((centers, cameras))
    for step in range(1, 4):
        for record in event["selection_vrus_by_blind_step"][str(step)]:
            instance = record["instance_token"]
            for j, key in ((step - 1, "previous_usable_fov_cameras"),
                           (step, "current_usable_fov_cameras")):
                centers, cameras = contexts[j]
                record[key] = sorted(channel for channel, camera in cameras.items()
                                     if (j == 0 or channel != "CAM_FRONT") and instance in centers
                                     and camera.contains(centers[instance]))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temp_name = handle.name
    os.replace(temp_name, path)


def main():
    args = cli()
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes

    official = set(create_splits_scenes()[args.split])
    requested = set(args.scene) if args.scene else official
    invalid = sorted(requested - official)
    if invalid:
        raise SystemExit(f"Outside official {args.split}: {', '.join(invalid)}. "
                         "scene-0061 belongs to train and mini_train.")
    version = SPLIT_VERSIONS[args.split]
    nusc = NuScenes(version=version, dataroot=str(args.dataroot), verbose=False)
    by_name = {scene["name"]: scene for scene in nusc.scene}
    missing = sorted(requested - by_name.keys())
    if missing:
        raise SystemExit(f"Missing metadata from {version}: {', '.join(missing)}")
    candidates, windows = [], {}
    for name in sorted(requested):
        event, count = earliest_event(nusc, by_name[name], args.min_speed, args.min_lateral_speed)
        windows[name] = count
        if event:
            candidates.append(event)
    selected = []
    used_logs = set()
    for event in sorted(candidates, key=weather_order):
        if event["log_token"] in used_logs:
            continue
        selected.append(event)
        used_logs.add(event["log_token"])
        if len(selected) == args.count:
            break
    if len(selected) < 2:
        raise SystemExit(f"Only {len(selected)} independent eligible scene/log(s) from "
                         f"{len(windows)} scenes, {sum(windows.values())} eligible four-frame windows; "
                         "two are required. No event file written.")
    for event in selected:
        add_view_context(nusc, event)
    manifest = {
        "version": version, "split": args.split, "selection": {
            "requested_count": args.count, "selected_count": len(selected),
            "min_speed_mps": args.min_speed, "min_abs_front_lateral_speed_mps": args.min_lateral_speed,
            "max_distance_m": 40.0, "split_scene_count": len(official),
            "scanned_scene_count": len(windows), "eligible_scene_count": len(candidates),
            "eligible_log_count": len({e["log_token"] for e in candidates}),
            "selected_scenes_with_admitted_clean_history_same_front_instance": sum(
                e["first_blind_step_admitted_same_front_instance"] for e in selected),
            "scenes_with_admitted_motion": sum(e["admitted_front_vru_motion"] for e in candidates),
            "scenes_with_admitted_2m_motion": sum(e["admitted_front_vru_moved_at_least_2m"]
                                                  for e in candidates),
            "eligible_window_count": sum(windows.values()), "eligible_windows_by_scene": windows,
            "policy": ("Official split. Per scene select a linked four-keyframe window with a "
                       "moving in-FOV pedestrian/bicycle in any blind step. Rank windows by "
                       "at least one 500 ms-admitted transition with GT displacement >=2 m, then "
                       "an admitted clean-to-blind1 moving target also in the clean front FOV, "
                       "then any admitted first-step motion, any admitted motion, any displacement >=2 m, earliest. "
                       "Across scenes prioritize admitted >=2 m motion, admitted same-instance clean-to-blind1, "
                       "any admitted first-step motion, any admitted motion, "
                       "night+rain/night/rain/other, any >=2 m displacement, then scene name. One event per log. "
                       "GT displacement is a selection opportunity, not a detection result. "
                       "No model predictions used."),
            "front_fov_test": "Global box center projected at CAM_FRONT timestamp using its calibrated sensor and ego pose, positive depth and within image bounds; not an occlusion label.",
            "scene_0061": "train / mini_train; excluded from both evaluation splits.",
        }, "events": selected,
    }
    write_json(args.out, manifest)
    print(f"Wrote {args.out} ({len(selected)} of {len(candidates)} eligible scenes).")
    for event in selected:
        print(f"{event['scene_name']} | {event['description']}")


if __name__ == "__main__":
    main()
