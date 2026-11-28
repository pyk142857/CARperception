"""Replay archived clean BEVFusion R50 detections at t and t-1 against official mini GT.

This is a box-only diagnostic. The camera, LiDAR, and neural network are never run.
Inputs are native CARperception ego-frame predictions and their exact archived packets.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from dataclasses import asdict

import numpy as np

from scipy.spatial.transform import Rotation

from evaluate import CLASSES, Item, compare, distance, eligible, evaluate_frame, frame_counts, match, model_stats
from ray_verify import RaySettings, verify_history_boxes


SNAPSHOT = "6fd045680338cfe835bbc12df4ef2e20f4b9bf54"
SOURCE_BASE = f"https://raw.githubusercontent.com/pyk142857/CARperception/{SNAPSHOT}/perception_lab/reports/deployment_4090_20261008"
SOURCES = {
    "predictions": SOURCE_BASE + "/bevfusion_reference/mini_val/predictions.json",
    "packets": SOURCE_BASE + "/inputs/mini_val_packets.json",
}
OFFICIAL_MINI_VAL = {"scene-0103", "scene-0916"}
CLASS_MAP = {
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "vehicle.bicycle": "bicycle",
}


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Context:
    def __init__(self, packet):
        lidar = packet["sensors"]["LIDAR_TOP"]
        self.ego_to_world = np.asarray(lidar["T_ego_to_global"])
        self.lidar_to_ego = np.asarray(lidar["T_sensor_to_ego"])
        self.ego = self.ego_to_world[:3, 3]
        self.world_to_lidar = np.linalg.inv(self.ego_to_world @ self.lidar_to_ego)
        self.box_geometry = {}
        self.velocity_xy = {}
        front = packet["sensors"]["CAM_FRONT"]
        self.world_to_cam = np.linalg.inv(np.asarray(front["T_ego_to_global"]) @ np.asarray(front["T_sensor_to_ego"]))
        self.intrinsic = np.asarray(front["K"])
        self.width, self.height = front["width"], front["height"]

    def item(self, key, xyz, score=1., observed=True):
        cam = (self.world_to_cam @ [*xyz, 1.])[:3]
        in_front = False
        if cam[2] > 0:
            u, v = (self.intrinsic @ cam)[:2] / cam[2]
            in_front = bool(0 <= u < self.width and 0 <= v < self.height)
        in_range = bool(np.linalg.norm(np.asarray(xyz[:2]) - self.ego[:2]) < 40.)
        return Item(str(key), tuple(xyz), float(score), in_front, in_range, observed)

    def predictions(self, record, score_min):
        result = defaultdict(list)
        for i, box in enumerate(record["boxes3d"]):
            cls = box["class_name"]
            if cls not in CLASSES or box["score"] < score_min:
                continue
            # Fix the project's subsequently identified extra bottom-to-center shift.
            corrected = np.asarray(box["center_xyz"]) - self.lidar_to_ego[:3, 2] * box["size_wlh"][2] / 2
            world = (self.ego_to_world @ [*corrected, 1.])[:3]
            key = f'{record["sample_token"]}_{i}'
            rot = Rotation.from_quat(np.roll(box["rotation_wxyz"], -1)).as_matrix()
            self.box_geometry[key] = (self.ego_to_world[:3,:3] @ rot[:,0], box["size_wlh"])
            # As in the archive exporter: velocity_xy is in its LiDAR-time ego frame.
            vel = self.ego_to_world[:3, :3] @ [*box["velocity_xy"], 0.]
            self.velocity_xy[key] = np.array([vel[0], vel[1], 0.])
            result[cls].append(self.item(key, world, box["score"]))
        return result


def eval_labels(meta, keep):
    cat = {r["token"]: r["name"] for r in read(meta / "category.json")}
    cls = {r["token"]: cat[r["category_token"]] for r in read(meta / "instance.json")}
    racks = defaultdict(list)
    by_sample = defaultdict(list)
    for ann in read(meta / "sample_annotation.json"):
        if ann["sample_token"] not in keep:
            continue
        category = cls[ann["instance_token"]]
        if category == "static_object.bicycle_rack":
            w, l, h = ann["size"]
            axes = Rotation.from_quat(np.roll(ann["rotation"], -1)).as_matrix()
            racks[ann["sample_token"]].append((np.array(ann["translation"]), axes, np.array([l,w,h])/2))
        if category in CLASS_MAP:
            by_sample[ann["sample_token"]].append((CLASS_MAP[category], ann))
    return by_sample, racks


def outside_racks(items, racks):
    """Exactly the devkit box center inclusion test, in the rotated rack coordinate frame."""
    return [p for p in items
            if not any(np.all(np.abs((np.array(p.xyz) - origin) @ axes) <= half)
                       for origin, axes, half in racks)]



def lidar_box(ctx, world_xyz, axis, size_wlh):
    w, length, h = size_wlh
    center = (ctx.world_to_lidar @ [*world_xyz, 1.])[:3]
    direction = ctx.world_to_lidar[:3, :3] @ axis
    return np.array([*center, length, w, h, np.arctan2(direction[1], direction[0])])


def footprints_overlap(first, second):
    """Separating-axis test for two yawed XY footprints."""
    def axes(b):
        co, si = np.cos(b[6]), np.sin(b[6])
        return np.array([[co, -si], [si, co]])
    r1, r2 = axes(first), axes(second)
    delta = second[:2] - first[:2]
    for axis in [*r1.T, *r2.T]:
        extents = np.abs(axis @ r1) @ first[3:5] / 2 + np.abs(axis @ r2) @ second[3:5] / 2
        if np.abs(axis @ delta) > extents:
            return False
    return True


def models(now, previous, ctx, old_geom, points, radius, velocities=None, dt=0.):
    carried = []
    for p in previous:
        if p.in_range:
            xyz = np.asarray(p.xyz)
            if velocities is not None:
                xyz = xyz + velocities[p.key] * dt
            carried.append(ctx.item(p.key, xyz, p.score))
    # An intentionally simple no-GT candidate policy. Preserve current detections;
    # use a previous candidate only if no current same-class center explains it.
    merged = now + [p for p in carried if p.in_range and
                    all(distance(p, q) >= radius for q in now if q.in_range)]
    extra = merged[len(now):]
    boxes = []
    for p in extra:
        boxes.append(lidar_box(ctx, p.xyz, *old_geom[p.key]))
    evidence = verify_history_boxes(points, boxes) if boxes else []
    kept = [p for p, d in zip(extra,evidence) if d["state"] != "contradicted"]
    return ({"clean_current": now, "stale_only": carried, "clean_plus_stale": merged,
             "clean_plus_verified_stale": now + kept},
            {p.key: (p, d) for p, d in zip(extra,evidence)})


def ghost_ids(result, old_gt, old_pred, current_gt, radius, old_radius):
    old_assoc = match([p for p in old_pred if p.in_range], eligible(old_gt), radius)
    isolated = [f for f in result.fp if all(distance(f, g) >= radius for g in current_gt)]
    links = match(isolated, result.old_anchors, old_radius)
    return {k: old_assoc[links[k]] for k in result.stale}



def run(args):
    frames = read(args.packets)
    preds = {r["sample_token"]: r for r in read(args.predictions)}
    packet_tokens = {p["sample_token"] for p in frames}
    scenes = {r["token"]: r for r in read(args.meta / "scene.json")}
    samples = {r["token"]: r for r in read(args.meta / "sample.json")}
    expected = {t for t, s in samples.items() if scenes[s["scene_token"]]["name"] in OFFICIAL_MINI_VAL}
    if packet_tokens != expected or set(preds) != expected or len(frames) != len(expected):
        raise ValueError("Inputs are not an exact cover of official mini_val")
    selection = None
    if args.manifest:
        selection = {f["sample_token"] for e in read(args.manifest)["events"]
                     for f in e["frames"] if f["step"] > 0}
        if not selection.issubset(packet_tokens):
            raise ValueError("Requested manifest frames missing from archive")
    labels, racks = eval_labels(args.meta, packet_tokens)
    settings = RaySettings()
    sweep_digests = {}
    history = {}
    totals, changes = defaultdict(Counter), defaultdict(Counter)
    scene_frames = Counter()
    distinct = defaultdict(set)
    durations = []
    by_frame = []
    contradiction_traces = []
    for packet in sorted(frames, key=lambda p: (p["scene_name"], p["timestamp_us"])):
        token, scene = packet["sample_token"], packet["scene_name"]
        ctx = Context(packet)
        sample = samples[token]
        if scenes[sample["scene_token"]]["name"] != scene or sample["timestamp"] != packet["timestamp_us"]:
            raise ValueError("Scene or timestamp mismatch")
        cur = ctx.predictions(preds[token], args.score)
        gt = defaultdict(list)
        for cls, ann in labels[token]:
            visible = (ann["num_lidar_pts"] + ann["num_radar_pts"]) > 0
            gt[cls].append(ctx.item(ann["instance_token"], ann["translation"], observed=visible))
        previous = history.get(scene)
        if previous and (selection is None or token in selection):
            prev_token, old_pred, old_gt, old_geom, old_vel = previous
            if sample["prev"] != prev_token:
                raise ValueError("Attempted to carry a nonconsecutive detection")
            dt = (sample["timestamp"] - samples[prev_token]["timestamp"]) / 1e6
            durations.append(dt)
            scene_frames[scene] += 1
            sweep_file = args.meta.parent / packet["sensors"]["LIDAR_TOP"]["relative_path"]
            points = np.fromfile(sweep_file, dtype="<f4").reshape(-1, 5)
            sweep_digests[token] = digest(sweep_file)
            for cls in CLASSES:
                variants, decisions = models(cur[cls], old_pred[cls], ctx, old_geom, points, args.match_m)
                moving, moving_decisions = models(cur[cls], old_pred[cls], ctx, old_geom, points,
                                                  args.match_m, velocities=old_vel, dt=dt)
                variants["clean_plus_velocity"] = moving["clean_plus_stale"]
                variants["clean_plus_verified_velocity"] = moving["clean_plus_verified_stale"]
                # Racks are used for scoring only; producers above receive no annotations.
                now_gt, prior_gt, prior_det = gt[cls], old_gt[cls], old_pred[cls]
                if cls == "bicycle":
                    variants = {k: outside_racks(v, racks[token]) for k, v in variants.items()}
                    now_gt = outside_racks(now_gt, racks[token])
                    prior_gt = outside_racks(prior_gt, racks[prev_token])
                    prior_det = outside_racks(prior_det, racks[prev_token])
                results = {k: evaluate_frame(now_gt, v, prior_gt, prior_det,
                                             args.match_m, args.old_radius)
                           for k, v in variants.items()}
                # Inspect the few actual vetoes only after prediction and fixed-threshold matching.
                merged = [p for p in variants["clean_plus_stale"] if p.in_range]
                current_matches = match(merged, eligible(now_gt), args.match_m)
                prior_matches = match([p for p in prior_det if p.in_range], eligible(prior_gt), args.match_m)
                prior_gt_lookup = {g.key: g for g in prior_gt}
                raw = {a["instance_token"]: a for n, a in labels[token] if n == cls}
                strict = ghost_ids(results["clean_plus_stale"], prior_gt, prior_det, now_gt, args.match_m, args.old_radius)
                for pid, (proposal, decision) in decisions.items():
                    if decision["state"] != "contradicted":
                        continue
                    anchor = current_matches.get(pid) or strict.get(pid) or prior_matches.get(pid)
                    trace = dict(scene=scene, sample_token=token, previous=prev_token, lag_s=dt,
                                 sample_timestamp_us=sample["timestamp"], detection_class=cls,
                                 front=proposal.front, proposal_key=pid, score=proposal.score,
                                 proposal_distance_m=float(np.linalg.norm(np.array(proposal.xyz[:2])-ctx.ego[:2])),
                                 matched_gt_now=current_matches.get(pid), matched_gt_previous=prior_matches.get(pid),
                                 strict_old_location_fp=(pid in strict), box_ray_evidence=decision)
                    if anchor in raw:
                        ann = raw[anchor]
                        trace["inspected_current_gt_instance"] = anchor
                        axis = Rotation.from_quat(np.roll(ann["rotation"], -1)).as_matrix()[:,0]
                        true_box = lidar_box(ctx, ann["translation"], axis, ann["size"])
                        stale_box = lidar_box(ctx, proposal.xyz, *old_geom[pid])
                        trace.update(current_gt_lidar_points=ann["num_lidar_pts"], current_gt_radar_points=ann["num_radar_pts"],
                                     current_gt_distance_m=float(np.linalg.norm(np.array(ann["translation"][:2]) - ctx.ego[:2])),
                                     center_error_to_current_gt_m=float(np.linalg.norm(np.array(proposal.xyz[:2])-ann["translation"][:2])),
                                     yawed_bev_footprints_overlap=footprints_overlap(stale_box, true_box),
                                     history_lwh=stale_box[3:6].tolist(), current_gt_lwh=true_box[3:6].tolist(),
                                     current_gt_ray_evidence=verify_history_boxes(points, [true_box])[0])
                        if anchor in prior_gt_lookup:
                            old = prior_gt_lookup[anchor]
                            trace["gt_center_displacement_m"] = float(np.linalg.norm(np.array(old.xyz[:2])-ann["translation"][:2]))
                            trace["old_gt_to_proposal_m"] = distance(old, proposal)
                    contradiction_traces.append(trace)
                for region in ("all", "front"):
                    for g in now_gt:
                        if g.observed and g.in_range and (region == "all" or g.front):
                            distinct[region, cls].add(g.key)
                    row = {"scene": scene, "current": token, "previous": prev_token, "dt_s": dt,
                           "region": region, "class": cls, "models": {}, "vs_clean_current": {},
                           "eligible_gt_instances": [g.key for g in eligible(now_gt) if region == "all" or g.front],
                           "ghost_instances": {},
                           "ray_states_before_evaluation_filter": dict(Counter(d["state"] for p,d in decisions.values() if region == "all" or p.front))}
                    for name, res in results.items():
                        counts = frame_counts(res, region)
                        totals[region, cls, name].update(counts)
                        row["models"][name] = dict(counts)
                        ids = ghost_ids(res, prior_gt, prior_det, now_gt, args.match_m, args.old_radius)
                        row["ghost_instances"][name] = sorted(ids[p.key] for p in res.fp if p.key in ids and (region == "all" or p.front))
                        if name != "clean_current":
                            delta = compare(results["clean_current"], res, region, args.match_m)
                            changes[region, cls, name].update(delta)
                            row["vs_clean_current"][name] = dict(delta)
                    row["velocity_vs_static"] = dict(compare(results["clean_plus_stale"],
                                                             results["clean_plus_velocity"],
                                                             region, args.match_m))
                    row["velocity_veto_vs_velocity"] = dict(compare(results["clean_plus_velocity"],
                                                                    results["clean_plus_verified_velocity"],
                                                                    region, args.match_m))
                    row["ray_states_after_velocity_before_evaluation_filter"] = dict(Counter(
                        d["state"] for p, d in moving_decisions.values() if region == "all" or p.front))
                    row["veto_vs_unverified"] = dict(compare(results["clean_plus_stale"],
                                                             results["clean_plus_verified_stale"],
                                                             region, args.match_m))
                    by_frame.append(row)
        history[scene] = token, cur, gt, ctx.box_geometry, ctx.velocity_xy
    if not by_frame:
        raise ValueError("No frame pairs selected.")
    return {
        "label": "Causal replay of archived clean boxes plus measured current raw LiDAR ray veto; no camera blackout, no LiDAR-only detector output, no feature inference",
        "all_pairs": summarize(by_frame), "lag_le_500_ms": summarize([r for r in by_frame if r["dt_s"] <= .5]),
        "history_scope": "Subset restricts detection timestamp lag only. The archived detector uses up to 9 preceding LiDAR sweeps, so it does not establish a 0.5-second total raw-input bound.",
        "ray_settings": asdict(settings), "current_sweep_sha256": sweep_digests,
        "every_ray_contradiction_inspected_after_scoring": contradiction_traces,
        "sources": SOURCES, "source_sha256": {n: digest(getattr(args, n)) for n in SOURCES},
        "metadata_sha256": {n: digest(args.meta / (n + ".json")) for n in
                            ["scene", "sample", "sample_annotation", "instance", "category"]},
        "split": "v1.0-mini/mini_val", "selection": "all consecutive pairs" if selection is None else "manifest three target keyframes per event",
        "events_or_frame_pairs_by_scene": dict(scene_frames), "score_min": args.score, "match_m_exclusive": args.match_m,
        "old_location_m_exclusive": args.old_radius, "lag_s_min_max": [min(durations), max(durations)],
        "classes": list(CLASSES), "projection": "Acquisition-time calibrated CAM_FRONT center projection; <40m horizontal from current LiDAR ego.",
        "matching": "Higher score first, nearest unmatched same-class GT within 2m. Require nonzero LiDAR+radar returns, SDK-equivalent per-frame rotated 3D bike-rack exclusion for GT/predictions in evaluation only. Diagnostic counts, not official mAP/NDS.",
        "models": {"clean_plus_velocity": "Forward project old clean box using its model-predicted ego velocity, rotated to world XY, by measured time lag; retain yaw/size/height. Apply the same current-distance deduplication.",
                   "clean_plus_verified_velocity": "Run same raw current sweep verifier on the model-velocity-compensated candidates, removing contradicted ones only.",
                   "clean_current": "Recorded undamaged R50 output at t",
                   "stale_only": "Previous-frame clean detections copied in global coordinates, no object-motion correction",
                   "clean_plus_verified_stale": "Same clean_plus_stale proposals, except a past box is rejected when the current raw single-sweep ray test contradicts it.",
                   "clean_plus_stale": "All current clean detections plus previous detections >=match_m from every same-class in-range current detection; no GT in any proposal."},
        "note": "Repeated frame-level observations are correlated. Isolated-old-location FP requires a prior matched object still observed, displaced >=match_m, with current FP near old detection and old GT. A zero is not proof of no ghosts.",
        "overall": [{"region": r, "class": c, "model": m, "unique_gt_instances": len(distinct[r,c]), **model_stats(count)}
                    for (r,c,m),count in sorted(totals.items())],
        "vs_clean_current": [{"region": r, "class": c, "model": m, **count}
                             for (r,c,m),count in sorted(changes.items())],
        "per_frame": by_frame,
    }


def summarize(rows):
    groups = sorted({(r["region"], r["class"]) for r in rows})
    out = []
    for region, name in groups:
        rs = [r for r in rows if r["region"] == region and r["class"] == name]
        ghosts = {k: sorted({g for r in rs for g in r["ghost_instances"][k]}) for k in rs[0]["models"]}
        models_out = {k: model_stats(sum((Counter(r["models"][k]) for r in rs), Counter())) for k in rs[0]["models"]}
        # Counter addition drops zeroes. Keep explicit diagnostic counts.
        for m in models_out.values():
            for key in ("gt","tp","fp","fn","old_location_fp","unresolved_old_location_fp"):
                m.setdefault(key, 0)
        change = Counter()
        rays = Counter()
        velocity = Counter()
        velocity_veto = Counter()
        velocity_rays = Counter()
        for r in rs:
            change.update(r["veto_vs_unverified"])
            rays.update(r["ray_states_before_evaluation_filter"])
            velocity.update(r["velocity_vs_static"])
            velocity_veto.update(r["velocity_veto_vs_velocity"])
            velocity_rays.update(r["ray_states_after_velocity_before_evaluation_filter"])
        out.append(dict(region=region, detection_class=name, pairs=len(rs),
                        unique_gt_instances=len({x for r in rs for x in r["eligible_gt_instances"]}),
                        models=models_out, strict_ghost_distinct_instances=ghosts,
                        veto_vs_unverified=dict(change), ray_states_before_evaluation_filter=dict(rays),
                        velocity_vs_static=dict(velocity), velocity_veto_vs_velocity=dict(velocity_veto),
                        velocity_ray_states_before_evaluation_filter=dict(velocity_rays)))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--meta", required=True, type=Path, help="Directory of official nuScenes v1.0-mini JSON tables.")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--score", type=float, default=.2)
    parser.add_argument("--match-m", type=float, default=2.)
    parser.add_argument("--old-radius", type=float, default=1.)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(args), indent=2, allow_nan=False), encoding="utf-8")
