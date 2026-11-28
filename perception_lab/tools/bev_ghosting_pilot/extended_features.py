"""Velocity-warp and softly weight *native pre-decoder* BEVFusion features.

No labels, associations, model retraining, or previously repaired outputs enter
the queue. Defaults cover the pilot's pedestrian and bicycle hypotheses. All
frames and poses refer to the actual faulted/clean feed at that instant.
"""
from dataclasses import dataclass

import numpy as np

from run_bev import footprint_owners, support_geometry
from soft_history import age_weight, ray_weights


@dataclass(frozen=True)
class Proposals:
    boxes: np.ndarray         # geometric-center x,y,z,length,width,height,yaw
    velocity_xy: np.ndarray   # m/s in the *source* LiDAR axes
    scores: np.ndarray
    classes: tuple


def source_proposals(detection, class_names, score_floor=0.2):
    """Consume the same bottom-center MIT detection that goes to its formatter."""
    from mmdet3d.datasets.nuscenes_dataset import output_to_nusc_box

    rows, velocities, scores, classes = [], [], [], []
    for box in output_to_nusc_box(detection):
        name = class_names[int(box.label)]
        if name not in ("pedestrian", "bicycle") or box.score < score_floor:
            continue
        direction = box.orientation.rotation_matrix[:, 0]
        rows.append([*box.center, box.wlh[1], box.wlh[0], box.wlh[2],
                     np.arctan2(direction[1], direction[0])])
        velocities.append(np.asarray(box.velocity[:2], dtype=float))
        scores.append(float(box.score))
        classes.append(name)
    return Proposals(np.asarray(rows, dtype=float).reshape(-1, 7),
                     np.asarray(velocities, dtype=float).reshape(-1, 2),
                     np.asarray(scores, dtype=float), tuple(classes))


def capture_baseline(model, batch):
    """Snapshot B before any in-place decoder operation, then remove the hook."""
    captured = []
    def capture(module, args):
        captured.append(args[0].detach().clone())

    hook = model.decoder["backbone"].register_forward_pre_hook(capture)
    try:
        baseline = model(**batch)[0]
    finally:
        hook.remove()
    if len(captured) != 1:
        raise ValueError("Expected exactly one native pre-decoder fused feature")
    return baseline, captured[0]


@dataclass(frozen=True)
class _Frame:
    token: str
    timestamp_us: int
    lidar_us: int
    oldest_raw_us: int
    pose: np.ndarray
    feature: object
    proposals: Proposals


def _transformed(proposals, transform, dt):
    before = proposals.boxes.copy()
    before[:, :3] = before[:, :3] @ transform[:3,:3].T + transform[:3,3]
    # Yaw-only detector boxes are upright in local LiDAR coordinates.
    directions = np.stack([np.cos(before[:,6]), np.sin(before[:,6])], axis=1) @ transform[:2,:2].T
    before[:,6] = np.arctan2(directions[:,1], directions[:,0])
    velocity = proposals.velocity_xy @ transform[:2,:2].T
    after = before.copy()
    after[:, :2] += velocity * dt
    return before, after


class FeatureHistory:
    def __init__(self, horizon_s=2.0, half_life_s=2.0, score_floor=0.2):
        if not (np.isfinite(horizon_s) and horizon_s > 0
                and np.isfinite(half_life_s) and half_life_s > 0
                and 0 <= score_floor <= 1):
            raise ValueError("Invalid history horizon, score or half-life")
        self.horizon_s = float(horizon_s)
        self.half_life_s = float(half_life_s)
        self.score_floor = float(score_floor)
        self._frames = []
        self._event = None
        self._step = -1

    def step(self, *, event_id, step, token, timestamp_us, lidar_us, oldest_raw_us,
             pose, feature, proposals, points, point_range, projection, width):
        """Return (C feature, D feature, trace); only cache B.

        Within each source map the highest scoring candidate owns an overlap.
        Across maps we average warped features with score × age weights. A cell's
        TOTAL history budget depends on the largest single source weight, so
        repeated snapshots do not multiply its confidence. D transfers the
        contradicted source's lost weight to the live feature. Outside current
        front-sector projected hypothesis footprints both tensors equal B.
        """
        import torch

        if step == 0:
            self._event, self._frames, self._step = event_id, [], -1
        if event_id != self._event or step != self._step + 1:
            raise ValueError("Each event must start at step 0 and proceed consecutively")
        if self._frames and (timestamp_us <= self._frames[-1].timestamp_us or
                             lidar_us <= self._frames[-1].lidar_us):
            raise ValueError("Keyframe and LiDAR timestamps must both increase")
        if oldest_raw_us > lidar_us:
            raise ValueError("The oldest consumed measurement cannot follow its LiDAR keyframe")
        if feature.ndim != 4 or feature.shape[0] != 1:
            raise ValueError("Expected batch-one pre-decoder BEV tensor")
        if (not np.isfinite(proposals.velocity_xy).all() or not np.isfinite(proposals.boxes).all()
                or not np.isfinite(proposals.scores).all() or (proposals.scores < self.score_floor).any()
                or (proposals.scores > 1).any()):
            raise ValueError("Historical proposals must contain valid detector boxes, velocities and scores")
        self._frames = [p for p in self._frames
                        if (timestamp_us - p.timestamp_us) <= round(self.horizon_s * 1e6)]
        # Accumulate differences to the live tensor in FP32. Unmodified cells
        # are selected from the original tensor on output, including for FP16.
        c_delta = torch.zeros_like(feature, dtype=torch.float32)
        d_delta = torch.zeros_like(feature, dtype=torch.float32)
        nx, ny = feature.shape[-2:]
        total = np.zeros((nx, ny), dtype=np.float32)
        peak = np.zeros_like(total)
        trace = {"source_frames": [], "used_tokens": [], "used_history_cells": 0,
                 "softened_history_cells": 0, "eligible_tokens": [p.token for p in self._frames]}
        changed = np.zeros(total.shape, dtype=bool)
        for prior in self._frames:
            dt = (lidar_us - prior.lidar_us) / 1e6
            source_age = (timestamp_us - prior.timestamp_us) / 1e6
            p = prior.proposals
            source_log = {"token": prior.token, "sample_age_s": source_age,
                          "lidar_age_s": dt, "oldest_raw_age_s": (lidar_us - prior.oldest_raw_us) / 1e6,
                          "num_proposals": len(p.boxes), "used_cells": 0, "evidence": []}
            trace["source_frames"].append(source_log)
            if not len(p.boxes):
                continue
            if prior.feature.shape != feature.shape or prior.feature.device != feature.device:
                raise ValueError("Shape/device changed within an event")
            transform = np.linalg.solve(pose, prior.pose)
            before, after = _transformed(p, transform, dt)
            warped, valid, xc, yc = support_geometry(
                prior.feature, point_range, transform, projection, width,
                motion=(before, after, p.scores))
            x, y = np.meshgrid(xc, yc, indexing="ij")
            owners = footprint_owners(x, y, after, p.scores)
            used = valid & (owners >= 0)
            if not used.any():
                continue
            source_log["used_cells"] = int(used.sum())
            trace["used_tokens"].append(prior.token)
            # Only hypotheses with a contributing BEV cell require verification.
            ids = np.unique(owners[used])
            evidence = ray_weights(points, after[ids], [p.classes[i] for i in ids], [dt] * len(ids))
            geometry = np.ones(len(after), dtype=np.float32)
            for i, record in zip(ids, evidence):
                geometry[i] = record["geometry_weight"]
                source_log["evidence"].append({"proposal": int(i), "class": p.classes[i],
                                               "score": float(p.scores[i]),
                                               "box_current_lidar": after[i].tolist(), **record})
            q = np.zeros_like(total)
            q[used] = p.scores[owners[used]] * age_weight(dt, self.half_life_s)
            geometric_q = q.copy()
            geometric_q[used] *= geometry[owners[used]]
            changed |= geometric_q < q
            total += q
            np.maximum(peak, q, out=peak)
            # If all contributing source tensors have the same value, fusing
            # one object twice cannot increase its influence beyond this cap.
            residual = warped.float() - feature.float()
            c_delta += residual * torch.as_tensor(q, device=feature.device)
            d_delta += residual * torch.as_tensor(geometric_q, device=feature.device)

        trace["used_history_cells"] = int((total > 0).sum())
        trace["softened_history_cells"] = int(changed.sum())
        c_feature = d_feature = feature
        if trace["used_history_cells"]:
            # Σq_i * residual_i times peak/((1+peak)Σq_i). Current always
            # keeps at least half of the cell's mass. Suppression in D does not
            # redistribute weight onto another unverified historical source.
            norm = np.divide(peak, (1.0 + peak) * total,
                             out=np.zeros_like(peak), where=total > 0)
            factor = torch.as_tensor(norm, device=feature.device)
            c_feature = (feature.float() + c_delta * factor).to(feature.dtype)
            if changed.any():
                d_feature = (feature.float() + d_delta * factor).to(feature.dtype)
            else:
                d_feature = c_feature

        # capture_baseline returns an owned pre-decoder snapshot. Store only
        # that exact *raw* tensor, never c_feature or d_feature.
        self._frames.append(_Frame(token, int(timestamp_us), int(lidar_us), int(oldest_raw_us),
                                   np.asarray(pose).copy(), feature.detach().clone(), proposals))
        self._step = step
        return c_feature, d_feature, trace
