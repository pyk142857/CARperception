"""Current-sweep ray evidence for an ego-aligned historical 3D proposal.

Input is the native nuScenes LIDAR_TOP sweep: (x, y, z, intensity, ring).
Both origin and boxes must use that sweep's coordinate frame. A box is
(cx, cy, cz, length_along_local_x, width_along_local_y, height, yaw_radians)
with a geometric center (not the bottom center). No accumulated sweeps,
predicted occupancy, annotations or future returns enter the verifier.

"contradicted" means multiple measured rays crossed the interior of the box
before returning. The gaps between sampled rays remain unobserved. Beams can
pass between spokes or limbs; this decision is only a veto on imported history.
"supported" means at least one interior return, not object identity or class.
"unknown" includes partial occlusion, near-boundary returns and sparse sampling.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RaySettings:
    # Heuristics in metres except for dimensionless coverage and angle bins.
    # Fixed diagnostic defaults, not fitted or calibrated probabilities.
    inset: float = 0.08
    shell: float = 0.08
    depth_margin: float = 0.25
    min_chord: float = 0.15
    min_rays: int = 4
    min_rings: int = 2
    min_azimuths: int = 2
    min_quadrants: int = 3
    side_fraction: float = 0.15
    azimuth_bin_deg: float = 0.20


def _boxes_array(boxes):
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.size == 0:
        return np.empty((0, 7))
    if boxes.ndim != 2 or boxes.shape[1] != 7:
        raise ValueError("boxes must be (M,7) geometric-center boxes in the current LiDAR frame")
    if not np.all(np.isfinite(boxes)) or np.any(boxes[:, 3:6] <= 0):
        raise ValueError("non-finite box or non-positive size")
    return boxes


def _current_beams(points):
    p = np.asarray(points)
    if p.ndim != 2 or p.shape[1] != 5:
        raise ValueError("expected an (N,5) raw single LIDAR_TOP sweep with ring as column 5")
    p = p[np.isfinite(p).all(axis=1)]
    xyz = p[:, :3].astype(np.float64)
    ranges = np.linalg.norm(xyz, axis=1)
    good = ranges > 1e-6
    xyz, ranges, rings = xyz[good], ranges[good], p[good, 4]
    if np.any(rings != np.round(rings)) or np.any((rings < 0) | (rings >= 32)):
        raise ValueError("column 5 must be the native nuScenes 32-beam ring id, not time lag")
    rings = rings.astype(np.int64)
    az = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360
    if not len(xyz):
        return xyz, xyz, ranges, rings, az

    # Keep the nearest return when a direction is represented more than once.
    # A later return behind a nearer hit is never independent free-space evidence.
    fine_az = np.rint(az / 0.01).astype(np.int64) % 36000
    order = np.lexsort((ranges, fine_az, rings))
    sorted_keys = (rings * 36000 + fine_az)[order]
    keep = order[np.r_[True, sorted_keys[1:] != sorted_keys[:-1]]]
    return xyz[keep], xyz[keep] / ranges[keep, None], ranges[keep], rings[keep], az[keep]


def _slab_intersections(origin, direction, half_size):
    # Ray origin is the scanner, expressed in box-local coordinates.
    # u is in metres because direction has unit length.
    parallel = np.abs(direction) < 1e-10
    within = (np.abs(origin) <= half_size) | ~parallel
    denom = np.where(parallel, 1.0, direction)
    a, b = (-half_size - origin) / denom, (half_size - origin) / denom
    near = np.max(np.where(parallel, -np.inf, np.minimum(a, b)), axis=1)
    far = np.min(np.where(parallel, np.inf, np.maximum(a, b)), axis=1)
    near = np.maximum(near, 0.)
    crosses = within.all(axis=1) & (far > near)
    return crosses, near, far


def _azimuth_window(sorted_az, center_az, distance, radius):
    # Reject measured directions that cannot reach even the circumscribing
    # horizontal disk. This includes nearer occluders on candidate rays.
    if distance <= radius:
        return slice(None)
    margin = np.degrees(np.arcsin(radius / distance)) + 1e-8
    start, stop = (center_az - margin) % 360., (center_az + margin) % 360.
    i = np.searchsorted(sorted_az, start, side="left")
    j = np.searchsorted(sorted_az, stop, side="right")
    if start <= stop:
        return slice(i, j)
    return np.r_[np.arange(i, len(sorted_az)), np.arange(j)]


def verify_history_boxes(points, boxes, settings=RaySettings()):
    """Classify M history candidates. Returns one JSON-compatible record per box."""
    boxes = _boxes_array(boxes)
    beams = _current_beams(points)
    order = np.argsort(beams[-1])
    all_xyz, all_dirs, all_ranges, all_rings, sorted_az = (v[order] for v in beams)
    result = []
    for box in boxes:
        center, half = box[:3], box[3:6] * 0.5
        center_az = np.degrees(np.arctan2(center[1], center[0]))
        ix = _azimuth_window(sorted_az, center_az, np.linalg.norm(center[:2]),
                             np.linalg.norm(half[:2] + settings.shell))
        xyz, direction, ranges, rings, az = (v[ix] for v in
                                              (all_xyz, all_dirs, all_ranges, all_rings, sorted_az))
        c, s = np.cos(box[6]), np.sin(box[6])
        rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        # Never enlarge a narrow pedestrian into a veto volume.
        inset = np.minimum(settings.inset, 0.25 * half)
        core = half - inset
        origin = -center @ rot
        local = (xyz - center) @ rot
        hits = (np.abs(local) <= core).all(axis=1)
        # Any nearby return above the box's floor guard makes clearing ambiguous.
        # Road returns just below or on the bottom plane are not material support.
        near_box = ((np.abs(local) <= (half + settings.shell)).all(axis=1)
                    & (local[:, 2] > -half[2] + inset[2]))
        intersects, near, far = _slab_intersections(origin, direction @ rot, core)
        interior_ray = intersects & ((far - near) >= settings.min_chord)
        passing = interior_ray & (ranges >= far + settings.depth_margin)
        blocked = interior_ray & (ranges < near - settings.depth_margin)
        marginal = interior_ray & ~passing & ~blocked
        pts = direction[passing] * ((near[passing] + far[passing]) * 0.5)[:, None]
        num_rings = int(len(np.unique(rings[passing])))
        # Use signed azimuth relative to the center, including wrap-around at 0 deg.
        rel_az = (az[passing] - center_az + 180.) % 360. - 180.
        num_az = int(len(np.unique(np.rint(rel_az / settings.azimuth_bin_deg))))
        quarters = 0
        if len(pts) and np.linalg.norm(center[:2]) > 1e-6:
            # Check coverage from the sensor's point of view in both lateral and
            # vertical directions. Do not count several beams all skimming one corner.
            tangent = np.array([-center[1], center[0]]) / np.linalg.norm(center[:2])
            half_width = np.abs(tangent @ rot[:2, :2]) @ core[:2]
            x = (pts[:, :2] - center[:2]) @ tangent / half_width
            z = (pts[:, 2] - center[2]) / core[2]
            away = (np.abs(x) >= settings.side_fraction) & (np.abs(z) >= settings.side_fraction)
            quarters = len(np.unique((x[away] > 0).astype(int) * 2 + (z[away] > 0)))
        distributed = (int(passing.sum()) >= settings.min_rays
                       and num_rings >= settings.min_rings
                       and num_az >= settings.min_azimuths
                       and quarters >= settings.min_quadrants)
        state, reason = "unknown", "insufficient_coverage"
        if hits.any():
            state, reason = "supported", "return_inside_core"
        elif near_box.any() or marginal.any():
            reason = "near_boundary_return"
        elif blocked.any():
            reason = "occluded_ray"
        elif np.all(np.abs(origin) <= half + settings.shell):
            reason = "scanner_inside_box"
        elif distributed:
            state, reason = "contradicted", "distributed_through_rays"
        result.append(dict(state=state, reason=reason, inside_returns=int(hits.sum()),
                           near_box_returns=int(near_box.sum()), blocked_rays=int(blocked.sum()),
                           passing_rays=int(passing.sum()), passing_rings=num_rings,
                           passing_azimuth_bins=num_az, covered_quadrants=int(quarters)))
    return result


def history_veto_mask(boxes, decisions, x_centers, y_centers):
    """Return boolean [X,Y], True only for unprotected contradicted history.

    Apply solely to imported historical features. Current visual/LiDAR evidence
    must be preserved. Unknown/supported candidates protect overlapping cells.
    """
    boxes = _boxes_array(boxes)
    if len(boxes) != len(decisions):
        raise ValueError("one ray decision is required per history box")
    xs, ys = (np.asarray(axis, dtype=np.float64) for axis in (x_centers, y_centers))
    if any(axis.ndim != 1 or not np.isfinite(axis).all() for axis in (xs, ys)):
        raise ValueError("x_centers and y_centers must be finite one-dimensional coordinates")
    veto = np.zeros((len(xs), len(ys)), dtype=bool)
    protected = np.zeros_like(veto)
    for box, d in zip(boxes, decisions):
        if d['state'] not in {'supported', 'contradicted', 'unknown'}:
            raise ValueError(f"unknown decision: {d['state']}")
        c, s = np.cos(box[6]), np.sin(box[6])
        rx, ry = box[3] / 2, box[4] / 2
        dx, dy = xs - box[0], ys - box[1]
        ix = np.flatnonzero(np.abs(dx) <= abs(c) * rx + abs(s) * ry)
        iy = np.flatnonzero(np.abs(dy) <= abs(s) * rx + abs(c) * ry)
        u, v = dx[ix, None], dy[None, iy]
        inside = (np.abs(c * u + s * v) <= rx) & (np.abs(-s * u + c * v) <= ry)
        raster = veto if d['state'] == 'contradicted' else protected
        raster[np.ix_(ix, iy)] |= inside
    return veto & ~protected
