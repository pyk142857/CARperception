"""Paired clip diagnostics for nuScenes-format detections. No labels enter inference."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


CLASSES = ("pedestrian", "bicycle")


@dataclass(frozen=True)
class Item:
    key: str
    xyz: tuple
    score: float = 1.0
    front: bool = True
    in_range: bool = True
    observed: bool = True


def distance(a, b):
    return math.hypot(a.xyz[0] - b.xyz[0], a.xyz[1] - b.xyz[1])


def match(detections, targets, radius):
    """Score-ordered, greedy nearest eligible target; ties follow stable input order."""
    used = set()
    pairs = {}
    for det in sorted(detections, key=lambda d: -d.score):
        candidates = ((distance(det, target), i, target) for i, target in enumerate(targets)
                      if target.key not in used)
        best = min(candidates, default=None)
        if best and best[0] < radius:
            pairs[det.key] = best[2].key
            used.add(best[2].key)
    return pairs


def eligible(gt):
    return [g for g in gt if g.observed and g.in_range]


@dataclass
class Result:
    gt: dict
    tp: set
    fp: list
    stale: set
    unresolved: set
    old_anchors: list
    moved_anchors: set


def evaluate_frame(current_gt, current_pred, old_gt, old_b, radius, old_radius):
    """Inputs are for one class. old_b is the previous raw B detector output."""
    scored_gt = eligible(current_gt)
    dets = [p for p in current_pred if p.in_range]
    matched = match(dets, scored_gt, radius)
    fp = [p for p in dets if p.key not in matched]
    old_dets = [p for p in old_b if p.in_range]
    prior_tp = match(old_dets, eligible(old_gt), radius)
    supported_old = [p for p in old_dets if p.key in prior_tp]
    prior_by_id = {g.key: g for g in old_gt}
    now_by_id = {g.key: g for g in current_gt}
    moved_anchors = set()
    for det_id, instance in prior_tp.items():
        now = now_by_id.get(instance)
        if now and now.observed and distance(prior_by_id[instance], now) >= radius:
            moved_anchors.add(det_id)

    # A duplicate near an annotated object, including out-of-range objects at
    # the evaluation boundary, is insufficient evidence of stale propagation.
    isolated_fp = [p for p in fp if all(distance(p, g) >= radius for g in current_gt)]
    at_old_location = match(isolated_fp, supported_old, old_radius)
    pred_by_id = {p.key: p for p in fp}
    stale, unresolved = set(), set()
    for pred_id, prior_det_id in at_old_location.items():
        instance = prior_tp[prior_det_id]
        now = now_by_id.get(instance)
        if now is None or not now.observed:
            unresolved.add(pred_id)
            continue
        old = prior_by_id[instance]
        if distance(old, now) >= radius and distance(pred_by_id[pred_id], old) < old_radius:
            stale.add(pred_id)

    return Result({g.key: g for g in scored_gt}, set(matched.values()), fp, stale, unresolved,
                  supported_old, moved_anchors)


def frame_counts(result, region):
    gt_ids = {k for k, g in result.gt.items() if region == "all" or g.front}
    fp_ids = {p.key for p in result.fp if region == "all" or p.front}
    anchors = {p.key for p in result.old_anchors if region == "all" or p.front}
    tp = result.tp & gt_ids
    return Counter(gt=len(gt_ids), tp=len(tp), fn=len(gt_ids - tp), fp=len(fp_ids),
                   old_location_fp=len(result.stale & fp_ids),
                   unresolved_old_location_fp=len(result.unresolved & fp_ids),
                   prior_b_tp_anchors=len(anchors),
                   prior_b_tp_anchors_confirmed_moved=len(result.moved_anchors & anchors))


def compare(reference, candidate, region, radius):
    applicable = {k for k, g in reference.gt.items() if region == "all" or g.front}
    prior_ids = {p.key for p in reference.fp if region == "all" or p.front}
    new_ids = {p.key for p in candidate.fp if region == "all" or p.front}
    # Match full-domain FP pools first, to avoid artificial disappearances on the ROI edge.
    same = match(candidate.fp, reference.fp, radius)
    removed = prior_ids - set(same.values())
    added = new_ids - set(same)
    return Counter(gained_tp=len((candidate.tp - reference.tp) & applicable),
                   lost_tp=len((reference.tp - candidate.tp) & applicable),
                   added_fp=len(added), removed_fp=len(removed),
                   added_old_location_fp=len(added & candidate.stale),
                   removed_old_location_fp=len(removed & reference.stale))


def model_stats(counts):
    out = dict(counts)
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    out["precision"] = tp / (tp + fp) if tp + fp else None
    out["recall"] = tp / (tp + fn) if tp + fn else None
    return out


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Sample:
    """Geometry in the correct sensor-time ego frames. Center-based front ROI."""
    def __init__(self, nusc, token):
        from pyquaternion import Quaternion
        self.sample = nusc.get("sample", token)
        lidar_sd = nusc.get("sample_data", self.sample["data"]["LIDAR_TOP"])
        self.ego = np.array(nusc.get("ego_pose", lidar_sd["ego_pose_token"])["translation"])
        front_sd = nusc.get("sample_data", self.sample["data"]["CAM_FRONT"])
        pose = nusc.get("ego_pose", front_sd["ego_pose_token"])
        calib = nusc.get("calibrated_sensor", front_sd["calibrated_sensor_token"])
        self.cam_ego_r = Quaternion(pose["rotation"]).rotation_matrix
        self.cam_ego_t = np.array(pose["translation"])
        self.cam_r = Quaternion(calib["rotation"]).rotation_matrix
        self.cam_t = np.array(calib["translation"])
        self.intrinsic = np.array(calib["camera_intrinsic"])
        self.width, self.height = front_sd["width"], front_sd["height"]
        self.anns = [nusc.get("sample_annotation", t) for t in self.sample["anns"]]
        self.bike_racks = [nusc.get_box(a["token"]) for a in self.anns
                           if a["category_name"] == "static_object.bicycle_rack"]

    def in_bike_rack(self, name, center):
        if name not in ("bicycle", "motorcycle") or not self.bike_racks:
            return False
        from nuscenes.utils.geometry_utils import points_in_box
        point = np.asarray(center, dtype=float).reshape(3, 1)
        return any(points_in_box(box, point)[0] for box in self.bike_racks)

    def item(self, key, xyz, score=1.0, observed=True):
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or not math.isfinite(score):
            raise ValueError(f"Invalid prediction/annotation center or score at {key}")
        cam_ego = (xyz - self.cam_ego_t) @ self.cam_ego_r
        cam = (cam_ego - self.cam_t) @ self.cam_r
        uvw = self.intrinsic @ cam
        front = bool(cam[2] > 0 and 0 <= uvw[0] / uvw[2] < self.width
                     and 0 <= uvw[1] / uvw[2] < self.height)
        return Item(key, tuple(xyz), score, front,
                    bool(np.linalg.norm((xyz - self.ego)[:2]) < 40.), observed)

    def labels(self, nusc):
        from nuscenes.eval.detection.utils import category_to_detection_name
        classes = defaultdict(list)
        for ann in self.anns:
            name = category_to_detection_name(ann["category_name"])
            if name in CLASSES and not self.in_bike_rack(name, ann["translation"]):
                classes[name].append(self.item(ann["instance_token"], ann["translation"],
                                     observed=ann["num_lidar_pts"] + ann["num_radar_pts"] > 0))
        return classes

    def predictions(self, boxes, token, score):
        classes = defaultdict(list)
        for i, box in enumerate(boxes):
            if box["sample_token"] != token:
                raise ValueError(f"Prediction stored under wrong sample {token}")
            confidence = float(box["detection_score"])
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError(f"Invalid detection_score at {token}/{i}")
            name = box["detection_name"]
            if name in CLASSES and confidence >= score and not self.in_bike_rack(name, box["translation"]):
                classes[name].append(self.item(str(i), box["translation"], confidence))
        return classes


def report(nusc, manifest, outputs, score, radius, old_radius):
    model_totals, diff_totals = defaultdict(Counter), defaultdict(Counter)
    by_frame = []
    pairs = [("B", "C")]
    if "A" in outputs:
        pairs.append(("A", "B"))
    if "D" in outputs:
        pairs.extend([("C", "D"), ("B", "D")])
        if "A" in outputs:
            pairs.append(("A", "D"))
    seen = set()
    for event in manifest["events"]:
        frames = event["frames"]
        if [f["step"] for f in frames] != [0, 1, 2, 3] or [f["phase"] for f in frames] != ["clean"] + ["blind"] * 3:
            raise ValueError("Event requires one clean + three consecutive blind keyframes")
        previous_labels, previous_b, previous_token = None, None, None
        for frame in frames:
            token, step = frame["sample_token"], frame["step"]
            if token in seen:
                raise ValueError(f"Overlapping sample {token}")
            seen.add(token)
            ctx = Sample(nusc, token)
            if ctx.sample["scene_token"] != event["scene_token"] or (step and ctx.sample["prev"] != previous_token):
                raise ValueError(f"Incorrect scene or nonconsecutive frames at {token}")
            labels = ctx.labels(nusc)
            predictions = {}
            for key, output in outputs.items():
                if not step and key != "B":
                    continue
                if token not in output:
                    raise ValueError(f"{key} lacks sample {token}; missing and empty detections are different")
                predictions[key] = ctx.predictions(output[token], token, score)
            if step:
                for cls in CLASSES:
                    results = {key: evaluate_frame(labels[cls], pred[cls], previous_labels[cls],
                                                   previous_b[cls], radius, old_radius)
                               for key, pred in predictions.items()}
                    for region in ("all", "front"):
                        row = dict(scene=event["scene_name"], sample_token=token, step=step,
                                   region=region, detection_class=cls, models={}, paired={})
                        for key, result in results.items():
                            counts = frame_counts(result, region)
                            row["models"][key] = model_stats(counts)
                            model_totals[region, cls, key].update(counts)
                        for left, right in pairs:
                            key = f"{right}-{left}"
                            delta = compare(results[left], results[right], region, radius)
                            row["paired"][key] = dict(delta)
                            diff_totals[region, cls, key].update(delta)
                        by_frame.append(row)
            previous_token, previous_labels, previous_b = token, labels, predictions["B"]
    if not by_frame:
        raise ValueError("Manifest yielded no blind frames.")
    model_rows = [dict(region=r, detection_class=c, model=m, **model_stats(v))
                  for (r, c, m), v in sorted(model_totals.items())]
    diff_rows = [dict(region=r, detection_class=c, comparison=m, **v)
                 for (r, c, m), v in sorted(diff_totals.items())]
    return dict(protocol=dict(range_m_exclusive=40, score_min_inclusive=score,
                              match_m_exclusive=radius, previous_location_m_exclusive=old_radius,
                              front_roi="CAM_FRONT center projection at camera timestamp; score classwise "
                                        "across all eligible <40m first, then count TP/FN by GT center "
                                        "and unmatched FP by predicted center.",
                              labels="Official detection class mapping and bike-rack exclusion: bicycle GT "
                                     "and predictions centered inside an oriented static bicycle-rack box "
                                     "are removed with nuScenes points_in_box. Require >0 lidar+radar "
                                     "annotation points. Fixed-threshold clip diagnostics do not compute official AP.",
                              history_proxy="An isolated unmatched FP close to the previous raw B true-positive "
                                            "prediction AND its prior GT center. The same tracked instance must "
                                            "still be observed in current GT and have moved by at least the "
                                            "match radius. Current near-GT duplicates are excluded. Missing or "
                                            "zero-return current annotation is unresolved. This conservative "
                                            "location proxy does not establish causation or capture every ghost.",
                              opportunities="Prior B true-positive anchors and confirmed moved anchors use the "
                                            "previous-time front ROI in front rows. These common exposure counts "
                                            "repeat across model rows; do not sum them across models.",
                              paired="Gained/lost TP uses GT instance IDs within the same frame. Added/removed FP "
                                     "uses score-ordered, same-class one-to-one location matching. Counted boxes "
                                     "across timesteps are repeated opportunities, not independent objects."),
                overall=model_rows, paired=diff_rows, by_event_step=by_frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--score", type=float, default=.2)
    parser.add_argument("--distance", type=float, default=2.)
    parser.add_argument("--old-radius", type=float, default=1.)
    for key in "ABCD":
        parser.add_argument(f"--{key}", required=key in "BC")
    args = parser.parse_args()
    if (not 0 <= args.score <= 1 or not math.isfinite(args.distance)
            or not math.isfinite(args.old_radius) or min(args.distance, args.old_radius) <= 0):
        parser.error("Require a score in [0,1] and positive finite distances")
    manifest = load_json(args.manifest)
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version=manifest["version"], dataroot=args.dataroot, verbose=False)
    outputs = {k: load_json(getattr(args, k))["results"] for k in "ABCD" if getattr(args, k)}
    summary = report(nusc, manifest, outputs, args.score, args.distance, args.old_radius)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
