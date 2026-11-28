"""Regression checks for paired FP attribution; needs only NumPy, no dataset."""

import importlib.util
import unittest
from unittest.mock import patch
from evaluate import Item, Sample, compare, evaluate_frame, frame_counts, model_stats, report


def item(key, x, score=1., **kwargs):
    return Item(key, (x, 0., 0.), score=score, **kwargs)


def score(gt, pred, old_gt, old_pred):
    return evaluate_frame(gt, pred, old_gt, old_pred, 2., 1.)


class DiagnosticsTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("nuscenes"), "nuScenes devkit required for rack geometry")
    def test_rotated_rack_excludes_both_gt_and_prediction(self):
        from nuscenes.utils.data_classes import Box
        from pyquaternion import Quaternion

        # Long axis along global y, not global x. Pedestrian inside remains eligible.
        ctx = Sample.__new__(Sample)
        box = Box([0, 0, 1], [1, 5, 2], Quaternion(axis=[0, 0, 1], degrees=90))
        ctx.bike_racks = [box]
        ctx.item = lambda key, xyz, score=1., observed=True: Item(key, tuple(xyz), score, observed=observed)
        rows = [("bicycle", [0, 2, 1]), ("bicycle", [2, 0, 1]),
                ("pedestrian", [0, 2, 1]), ("bicycle", [0, 2, 3])]
        names = {"bicycle": "vehicle.bicycle", "pedestrian": "human.pedestrian.adult"}
        ctx.anns = [dict(instance_token=str(i), category_name=names[name], translation=xyz,
                         num_lidar_pts=1, num_radar_pts=0) for i, (name, xyz) in enumerate(rows)]
        boxes = [dict(sample_token="t", detection_name=name, detection_score=.5,
                      translation=xyz) for name, xyz in rows]
        for groups in (ctx.labels(None), ctx.predictions(boxes, "t", .2)):
            self.assertEqual([obj.key for obj in groups["bicycle"]], ["1", "3"])
            self.assertEqual([obj.key for obj in groups["pedestrian"]], ["2"])

    def test_paired_moved_target_and_veto_harm(self):
        old_gt = [item("cyc", 10), item("keep", 20)]
        old_pred = [item("p1", 10.2), item("p2", 20)]
        now_gt = [item("cyc", 13), item("keep", 20), item("new", 30)]
        b = score(now_gt, [item("b1", 13)], old_gt, old_pred)
        c = score(now_gt, [item("c1", 13), item("c2", 10.1), item("c3", 20)],
                  old_gt, old_pred)
        d = score(now_gt, [item("d1", 13)], old_gt, old_pred)
        self.assertEqual(c.stale, {"c2"})
        self.assertEqual(compare(b, c, "front", 2)["added_old_location_fp"], 1)
        cd = compare(c, d, "front", 2)
        self.assertEqual((cd["lost_tp"], cd["removed_old_location_fp"]), (1, 1))
        self.assertEqual(model_stats(frame_counts(c, "all"))["recall"], 2/3)

    def test_missing_annotation_is_unknown(self):
        prior_gt, prior_pred = [item("target", 10)], [item("old", 10)]
        for now_gt in ([], [item("target", 15, observed=False)]):
            r = score(now_gt, [item("ghost_candidate", 10)], prior_gt, prior_pred)
            self.assertFalse(r.stale)
            self.assertEqual(r.unresolved, {"ghost_candidate"})

    def test_duplicate_and_unpredicted_prior_are_not_ghosts(self):
        old = [item("departed", 10)]
        preds = [item("a", 10, .9), item("b", 10)]
        r = score([item("new", 10), item("departed", 15)], preds, old, [item("o", 10)])
        self.assertEqual(len(r.fp), 1)
        self.assertFalse(r.stale)
        self.assertFalse(score([item("departed", 15)], [item("a", 10)], old, []).stale)

    def test_front_projection_after_matching(self):
        r = score([item("edge", 3, front=False), item("front", 8)],
                  [item("p", 3.1), item("f", 8.1, front=False), item("u", 16)], [], [])
        counts = frame_counts(r, "front")
        self.assertEqual((counts["gt"], counts["tp"], counts["fp"]), (1, 1, 1))

    def test_four_frame_report_and_missing_input(self):
        frames = [dict(step=n, sample_token=str(n), phase="blind" if n else "clean")
                  for n in range(4)]
        manifest = {"events": [dict(scene_name="test", scene_token="s", frames=frames)]}

        class Context:
            def __init__(self, nusc, token):
                self.index = int(token)
                self.sample = dict(scene_token="s", prev=str(self.index - 1))

            def labels(self, nusc):
                return dict(pedestrian=[item("ped", self.index * 3)], bicycle=[])

            def predictions(self, boxes, token, score_cut):
                return dict(pedestrian=boxes, bicycle=[])

        b = {str(n): [item("b", n * 3)] for n in range(4)}
        c = {str(n): [item("good", n * 3), item("stale", (n - 1) * 3)]
             for n in range(1, 4)}
        with patch("evaluate.Sample", Context):
            stats = report(None, manifest, dict(A=b, B=b, C=c, D=b), .2, 2., 1.)
            row = next(r for r in stats["paired"] if r["comparison"] == "D-C"
                       and r["detection_class"] == "pedestrian" and r["region"] == "front")
            self.assertEqual(row["removed_old_location_fp"], 3)
            self.assertEqual(row["lost_tp"], 0)
            with self.assertRaisesRegex(ValueError, "B lacks sample 0"):
                report(None, manifest, dict(B=c, C=c), .2, 2., 1.)


if __name__ == "__main__":
    unittest.main()
