"""Weights for measured historical objects in a frozen-detector diagnostic.

Only call ray_weights on historical hypotheses after velocity propagation. Supply
one *current*, post-fault native LiDAR sweep (never accumulated points). The
factors are predeclared diagnostic score multipliers, not calibrated posterior
probabilities. Neither the occupancy checks nor the weights consume annotations.
"""
from dataclasses import replace
import math

import numpy as np

from ray_verify import RaySettings, verify_history_boxes


CORE_VOLUME_FRACTION = 0.30
CLASS_BASE_UNCERTAINTY_M = {"pedestrian": 0.25, "bicycle": 0.15}
CLASS_VELOCITY_UNCERTAINTY_MPS = {"pedestrian": 0.30, "bicycle": 0.20}
RANGE_UNCERTAINTY_M_PER_M = 0.01
CORE_PENALTY = 0.80
EDGE_PENALTY = 0.20
# The scaled cuboid already defines the core. An additional inset would
# silently reduce the advertised 30 percent volume.
RAY_SETTINGS = replace(RaySettings(), inset=0.0)


def age_weight(age_s, half_life_s=2.0):
    """Decay since the raw detection was measured, even while it is occluded."""
    if not math.isfinite(age_s) or age_s < 0:
        raise ValueError("age_s must be finite and nonnegative")
    if not math.isfinite(half_life_s) or half_life_s <= 0:
        raise ValueError("half_life_s must be finite and positive")
    return 2.0 ** (-age_s / half_life_s)


def propagate_xyz(xyz_world, velocity_world_xy, age_s):
    """Constant horizontal velocity, using the time since the source measurement."""
    if not math.isfinite(age_s) or age_s < 0:
        raise ValueError("age_s must be finite and nonnegative")
    xyz = np.asarray(xyz_world, dtype=np.float64)
    velocity = np.asarray(velocity_world_xy, dtype=np.float64)
    if xyz.shape != (3,) or velocity.shape not in ((2,), (3,)):
        raise ValueError("expected xyz and a horizontal velocity in world coordinates")
    if not (np.isfinite(xyz).all() and np.isfinite(velocity[:2]).all()):
        raise ValueError("nonfinite position or horizontal velocity")
    result = xyz.copy()
    result[:2] += velocity[:2] * age_s
    return result


def ray_weights(points, boxes_current_lidar, classes, ages_s):
    """Return JSON-serializable audits and multipliers applied alongside age decay.

    'core_clear' requires distributed rays through the central 30% of the
    *volume*, in three dimensions. 'edge_clear' permits a weaker score
    reduction for multiple independently sampled paths in the full cuboid.
    Any nearby/inside returns or blocking surfaces override clearing.
    Insufficient or absent coverage gives a neutral geometry multiplier; a
    caller multiplies by the *same* age decay in both the baseline and the
    geometry arm. No result deletes a hypothesis or increases its raw score.
    """
    boxes = np.asarray(boxes_current_lidar, dtype=np.float64)
    if not (len(boxes) == len(classes) == len(ages_s)):
        raise ValueError("provide one class and age for each history box")
    if boxes.shape == (0,) or boxes.shape == (0, 7):
        return []
    if boxes.ndim != 2 or boxes.shape[1] != 7:
        raise ValueError("boxes must have shape (N,7), in the current LiDAR frame")
    ages = np.asarray(ages_s, dtype=np.float64)
    if ages.shape != (len(boxes),) or not np.isfinite(ages).all() or (ages < 0).any():
        raise ValueError("one finite nonnegative source age is required per box")
    cores = boxes.copy()
    cores[:, 3:6] *= CORE_VOLUME_FRACTION ** (1.0 / 3.0)
    # One sorting pass over the native beams for the entire set.
    observations = verify_history_boxes(points, np.concatenate([boxes, cores]), RAY_SETTINGS)
    full_observations, core_observations = observations[:len(boxes)], observations[len(boxes):]
    output = []
    for box, cls, age, outer, core in zip(boxes, classes, ages, full_observations, core_observations):
        radius_m = math.hypot(box[0], box[1])
        uncertainty_m = (CLASS_BASE_UNCERTAINTY_M.get(cls, 0.15)
                         + RANGE_UNCERTAINTY_M_PER_M * radius_m
                         + CLASS_VELOCITY_UNCERTAINTY_MPS.get(cls, 0.20) * age)
        half_width_m = min(box[3], box[4]) * 0.5
        reliability = half_width_m / (half_width_m + uncertainty_m)

        evidence, penalty = "unknown", 0.0
        if outer["state"] == "supported":
            evidence = "supported"
        elif outer["reason"] in ("occluded_ray", "near_boundary_return", "scanner_inside_box"):
            evidence = outer["reason"]
        elif core["state"] == "contradicted":
            evidence, penalty = "core_clear", CORE_PENALTY
        elif (outer["passing_rays"] >= 2 and
              (outer["passing_rings"] >= 2 or outer["passing_azimuth_bins"] >= 2)):
            evidence, penalty = "edge_clear", EDGE_PENALTY
        output.append({
            "evidence": evidence,
            "geometry_weight": float(1.0 - penalty * reliability),
            "uncertainty_m": float(uncertainty_m),
            "core_volume_fraction": CORE_VOLUME_FRACTION,
            "core": core,
            "outer": outer,
        })
    return output
