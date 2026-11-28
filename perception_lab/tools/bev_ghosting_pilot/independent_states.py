"""Offline GT and disjoint-ring slices for front VRU history diagnostics.

No detector proposal, confidence, online mask or history decision enters these
labels. B verifies the annotated vacancy with sampled rays; it does not certify
every cubic centimetre is empty. A is deliberately conservative: possible partial
visibility or unobserved space alone is insufficient. Counts for A and B refer
to current objects and previous locations respectively; they are not complements.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from archived_proxy import CLASS_MAP, Context, footprints_overlap, read

SIGNS = np.array(list(product((-1., 1.), repeat=3)))


class Region:
    def __init__(self, ann, category):
        self.identity = ann["instance_token"]
        self.category = category
        self.center = np.asarray(ann["translation"], dtype=float)
        self.rotation = Rotation.from_quat(np.roll(ann["rotation"], -1)).as_matrix()
        w, length, h = ann["size"]
        self.half = np.array([length, w, h]) / 2
        self.corners = self.center + (SIGNS*self.half) @ self.rotation.T
        yaw = np.arctan2(self.rotation[1, 0], self.rotation[0, 0])
        self.box = np.r_[self.center, self.half*2, yaw]
        self.lidar = ann["num_lidar_pts"]
        self.radar = ann["num_radar_pts"]

    def contains(self, point):
        return bool((np.abs((point-self.center) @ self.rotation) <= self.half).all())

    def contains_xy(self, xyz):
        yaw = self.box[6]
        c, s = np.cos(yaw), np.sin(yaw)
        q = np.asarray(xyz)[:2]-self.center[:2]
        return bool(np.all(np.abs(q @ np.array([[c, -s], [s, c]])) <= self.half[:2]))


def _intersections(origin, directions, half):
    """Intersect positive rays with an axis-aligned box in its local frame."""
    parallel = np.abs(directions) < 1e-10
    denominator = np.where(parallel, 1., directions)
    lo, hi = (-half-origin)/denominator, (half-origin)/denominator
    near = np.maximum(0., np.where(parallel, -np.inf, np.minimum(lo, hi)).max(axis=1))
    far = np.where(parallel, np.inf, np.maximum(lo, hi)).min(axis=1)
    valid = (~(parallel & (np.abs(origin) > half)).any(axis=1)) & (far > near)
    return valid, near, far


def blocks_entire_box(sensor_origin, corners, blockers):
    """Require one conservative inner vehicle cuboid in front of all eight rays."""
    for blocker in blockers:
        origin = (sensor_origin-blocker.center) @ blocker.rotation
        if np.all(np.abs(origin) <= blocker.half):
            continue
        rays = (corners-sensor_origin) @ blocker.rotation
        cross, enter, _ = _intersections(origin, rays, blocker.half * 0.8)
        if np.all(cross & (enter < 1.-1e-6)):
            return True
    return False


class Camera:
    def __init__(self, cam):
        self.pose = np.asarray(cam["T_ego_to_global"]) @ np.asarray(cam["T_sensor_to_ego"])
        self.intrinsics = np.asarray(cam["K"])
        self.width, self.height = cam["width"], cam["height"]

    def outside(self, corners):
        # Exclude only if the entire cuboid lies outside one frustum plane.
        xyz = (corners-self.pose[:3, 3]) @ self.pose[:3, :3]
        u, v, z = (xyz @ self.intrinsics.T).T
        return any(np.all(halfspace <= 0.) for halfspace in
                   (z, u, self.width*z-u, v, self.height*z-v))


class Frame:
    def __init__(self, packet, objects, front_blind):
        self.ctx = Context(packet)
        self.regions = objects
        self.by_id = {region.identity: region for region in objects}
        self.eligible = {}
        racks = [r for r in objects if r.category == "static_object.bicycle_rack"]
        for obj in objects:
            if obj.category not in CLASS_MAP or obj.lidar+obj.radar == 0:
                continue
            item = self.ctx.item(obj.identity, obj.center)
            if not item.in_range or not item.front:
                continue
            if CLASS_MAP[obj.category] == "bicycle" and any(r.contains(obj.center) for r in racks):
                continue
            self.eligible[obj.identity] = obj
        self.blockers = [r for r in objects if r.category.startswith("vehicle.bus") or
                         r.category in {"vehicle.truck", "vehicle.trailer"}]
        self.cameras = [Camera(v) for name, v in packet["sensors"].items()
                        if name.startswith("CAM_") and (name != "CAM_FRONT" or not front_blind)]
        lidar = packet["sensors"]["LIDAR_TOP"]
        self.ego_rot = np.asarray(lidar["T_ego_to_global"])[:3, :3]
        self.lidar_pose = np.asarray(lidar["T_ego_to_global"]) @ np.asarray(lidar["T_sensor_to_ego"])
        self.lidar_file = lidar["relative_path"]


def in_dead_sector(corners, origin, ego_rot, half_angle):
    if half_angle is None:
        return False
    directions = (corners-origin) @ ego_rot
    bearings = np.degrees(np.arctan2(directions[:, 1], directions[:, 0]))
    return bool(np.all(np.abs(bearings) < half_angle))


def vacancy_supported(region, origin, world_points, rings):
    """Separate evaluation-only returns lie beyond the central, above-floor volume.

    Do not call the policy's ray verifier, use its boxes, or derive labels from its
    mask. A missing or ambiguous reference yields unknown even if all GT moved.
    """
    if not len(world_points):
        return False
    # Near/far static ground or other material inside the body contradicts vacancy.
    extent = region.half
    orientation = region.rotation
    local_origin = (origin-region.center) @ orientation
    endpoints = (world_points-region.center) @ orientation
    in_body = ((np.abs(endpoints[:, :2]) <= extent[:2]).all(axis=1) &
               (endpoints[:, 2] > -extent[2]+0.10) & (endpoints[:, 2] <= extent[2]))
    if in_body.any():
        return False
    directions = endpoints - local_origin
    length = np.linalg.norm(directions, axis=1)
    units = directions/np.maximum(length[:, None], 1e-12)
    hit, near, far = _intersections(local_origin, units, extent*np.array([0.8, 0.8, 0.8]))
    if np.any(hit & (length < near)):
        return False  # competing nearer geometry
    passes = hit & (length > far + 0.25) & (far-near >= 0.12)
    return bool(passes.sum() >= 3 and len(np.unique(rings[passes])) >= 2)


def clear_at_following_keyframe(vacated, frame, following, moved_id):
    """Require a tracked object to stay away and reject possible intervening entry.

    Paired GT trajectories use straight centre segments buffered by both full
    footprints' circumscribed radii. New/disappearing annotations within a
    further 2 m of the old body are ambiguous. This is a conservative diagnostic
    between keyframes, not ground truth for arbitrary sub-keyframe manoeuvres.
    """
    if following is None or moved_id not in following.by_id:
        return False
    moved = following.by_id[moved_id]
    if not (moved.lidar + moved.radar):
        return False
    centre = vacated.center[:2]
    old_r = np.linalg.norm(vacated.half[:2])
    for other_id in frame.by_id.keys() | following.by_id.keys():
        a = frame.by_id.get(other_id)
        b = following.by_id.get(other_id)
        if a is None or b is None:
            single = a if a is not None else b
            if np.linalg.norm(single.center[:2]-centre) <= old_r+np.linalg.norm(single.half[:2])+2.0:
                return False
            continue
        xy = a.center[:2]
        delta = b.center[:2]-xy
        progress = float(np.clip((centre-xy) @ delta / max(delta @ delta, 1e-12), 0., 1.))
        nearest = xy + progress*delta
        other_r = max(np.linalg.norm(a.half[:2]), np.linalg.norm(b.half[:2]))
        if np.linalg.norm(nearest-centre) <= old_r+other_r:
            return False
    return True


def transform_from_row(row):
    pose = np.eye(4)
    pose[:3,:3] = Rotation.from_quat(np.roll(row["rotation"], -1)).as_matrix()
    pose[:3,3] = row["translation"]
    return pose


class IndependentStates:
    """Offline annotations per pair of existing keyframes from the same scene."""
    def __init__(self, meta, packets, *, dataroot=None, sector_deg=None, front_blind=True):
        meta = Path(meta)
        self.root = Path(dataroot) if dataroot else meta.parent
        self.sector_deg = sector_deg
        if sector_deg is not None and not (0 < sector_deg < 90):
            raise ValueError("sector_deg is the half-width in degrees, or None")
        self.packets = {p["sample_token"]: p for p in packets}
        categories = {r["token"]:r["name"] for r in read(meta/"category.json")}
        by_id = {r["token"]:categories[r["category_token"]] for r in read(meta/"instance.json")}
        by_sample = {token: [] for token in self.packets}
        for ann in read(meta/"sample_annotation.json"):
            if ann["sample_token"] in by_sample:
                by_sample[ann["sample_token"]].append(Region(ann, by_id[ann["instance_token"]]))
        self.frames = {t:Frame(p, by_sample[t], front_blind) for t,p in self.packets.items()}
        self.samples = {r["token"]:r for r in read(meta/"sample.json") if r["token"] in self.packets}
        self.sample_data = {r["token"]:r for r in read(meta/"sample_data.json")}
        self.pose = {r["token"]:r for r in read(meta/"ego_pose.json")}
        self.calibration = {r["token"]:r for r in read(meta/"calibrated_sensor.json")}

    @lru_cache(maxsize=8)
    def _future_pair(self, token):
        """Load exactly two subsequent non-key scans, each sampled within 110 ms."""
        lidar = self.packets[token]["sensors"]["LIDAR_TOP"]
        current = self.sample_data[lidar["sample_data_token"]]
        start = current["timestamp"]
        scans = []
        for _ in range(2):
            if not current["next"]:
                return "missing_at_scene_end", ()
            current = self.sample_data[current["next"]]
            if current["is_key_frame"] or not 0 < current["timestamp"]-start <= 110_000:
                return "invalid_or_missing_timing", ()
            path = self.root/current["filename"]
            if not path.is_file():
                return "missing_scan_file", ()
            raw = np.fromfile(path, dtype="<f4").reshape(-1, 5)
            rows = np.isfinite(raw).all(axis=1) & (np.linalg.norm(raw[:,:3],axis=1)>1e-6)
            raw = raw[rows]
            ring = raw[:,4].astype(int)
            if not np.array_equal(ring,raw[:,4]) or np.any((ring<0)|(ring>=32)):
                raise ValueError("invalid evaluation-only future reference ring")
            transform = (transform_from_row(self.pose[current["ego_pose_token"]]) @
                         transform_from_row(self.calibration[current["calibrated_sensor_token"]]))
            xyz = raw[:,:3] @ transform[:3,:3].T + transform[:3,3]
            scans.append((transform[:3,3], xyz, ring))
        return "complete", tuple(scans)


    @lru_cache(maxsize=8)
    def _reference(self, token):
        frame = self.frames[token]
        points = np.fromfile(self.root / frame.lidar_file, dtype="<f4").reshape(-1,5)
        if not np.isfinite(points).all():
            raise ValueError("non-finite reference LiDAR")
        ring = points[:,4].astype(int)
        if not np.array_equal(ring, points[:,4]) or np.any((ring < 0) | (ring >= 32)):
            raise ValueError("expected original nuScenes ring in column five")
        selected = ring % 4 == 0
        if self.sector_deg is not None:
            # Clean returns removed by the input fault are not available to the
            # online gate at all. They are additional independent label evidence.
            sensor_to_ego = self.packets[token]["sensors"]["LIDAR_TOP"]["T_sensor_to_ego"]
            direction = points[:, :3] @ np.asarray(sensor_to_ego)[:3, :3].T
            azimuth = np.degrees(np.arctan2(direction[:, 1], direction[:, 0]))
            selected |= np.abs(azimuth) <= self.sector_deg
        pts = points[selected,:3] @ frame.lidar_pose[:3, :3].T + frame.lidar_pose[:3,3]
        return pts, ring[selected]

    @lru_cache(maxsize=4096)
    def _blind(self, token, identity):
        frame = self.frames[token]
        now = frame.eligible[identity]
        # Expand candidate for the test: near-FOV and silhouette boundaries stay unknown.
        padded = now.center + (SIGNS*(now.half+0.15)) @ now.rotation.T
        lidar_origin = frame.lidar_pose[:3,3]
        sector = in_dead_sector(padded, lidar_origin, frame.ego_rot, self.sector_deg)
        if not sector:
            if now.lidar > 0 or not blocks_entire_box(lidar_origin, padded, frame.blockers):
                return False
        for cam in frame.cameras:
            if not cam.outside(padded) and not blocks_entire_box(cam.pose[:3,3], padded, frame.blockers):
                return False
        return True

    def contains_vacated(self, anchor_token, identity, xyz_world):
        return self.frames[anchor_token].eligible[identity].contains_xy(xyz_world)

    @lru_cache(maxsize=2048)
    def classify(self, anchor_token, now_token):
        p, q = self.packets[anchor_token], self.packets[now_token]
        if p["scene_token"] != q["scene_token"] or p["timestamp_us"] >= q["timestamp_us"]:
            raise ValueError("expected a previous keyframe from the same scene")
        old, current = self.frames[anchor_token], self.frames[now_token]
        A, B, future_B, relocated = set(), {}, {}, {}
        future_status = "no_relocated_candidate"
        counts = Counter()
        for identity, prev in old.eligible.items():
            if identity not in current.eligible:
                counts["current_ineligible_or_unresolved"] += 1
                continue
            obj = current.eligible[identity]
            if prev.lidar and self._blind(now_token, identity):
                A.add(identity)
            if np.linalg.norm(prev.center[:2]-obj.center[:2]) < 2.0:
                continue
            item = current.ctx.item(identity, prev.center)
            if not item.front or not item.in_range:
                continue
            # All annotated categories, including filtered/out-of-class occupants.
            if any(np.linalg.norm(prev.center[:2]-other.center[:2]) <=
                   np.linalg.norm(prev.half[:2])+np.linalg.norm(other.half[:2]) and
                   footprints_overlap(prev.box, other.box) for other in current.regions):
                continue
            relocated[identity] = tuple(prev.center)
            points, rings = self._reference(now_token)
            if vacancy_supported(prev, current.lidar_pose[:3,3], points, rings):
                B[identity] = tuple(prev.center)
            next_token = self.samples[now_token]["next"]
            following = self.frames.get(next_token)
            future_status, future_scans = self._future_pair(now_token)
            if future_status != "complete":
                counts["B_future_unavailable_"+future_status] += 1
                continue
            if not clear_at_following_keyframe(prev, current, following, identity):
                counts["B_future_unresolved_GT_segment"] += 1
                continue
            if all(vacancy_supported(prev, origin, world, ids) for origin, world, ids in future_scans):
                future_B[identity] = tuple(prev.center)
        counts.update(A=len(A), B_verified=len(B), B_gt_only=len(relocated),
                      B_without_clear_reference=len(relocated)-len(B))
        counts["B_future_verified"] = len(future_B)
        return {"A": A, "B": B, "B_reserved": B, "B_future": future_B,
                "B_gt_only": relocated, "counts": dict(counts), "future_scan_status": future_status}
