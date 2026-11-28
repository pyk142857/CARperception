"""Geometric boundary and disjoint-reference regressions."""
import unittest

import numpy as np

from independent_states import Camera, Frame, IndependentStates, Region, blocks_entire_box, clear_at_following_keyframe, in_dead_sector, vacancy_supported


def box(identity, center=(10.,0.,0.), size=(1.,2.,2.), category="human.pedestrian.adult"):
    return Region({"instance_token": identity, "translation": center, "rotation": [1,0,0,0],
                   "num_lidar_pts": 1, "num_radar_pts": 0, "size": size}, category)


class SpatialSlices(unittest.TestCase):
    def test_outside_uses_whole_target(self):
        cam = Camera({"T_ego_to_global":np.eye(4), "T_sensor_to_ego":np.eye(4),
                      "K":[[100,0,50],[0,100,50],[0,0,1]], "width":100, "height":100})
        target = box("t",(5.2,0,10.))
        self.assertFalse(cam.outside(target.corners))
        self.assertTrue(cam.outside(target.corners + [5.,0.,0.]))

    def test_blocker_must_intercept_whole_target_before_it(self):
        origin = np.zeros(3)
        target = box("t")
        self.assertTrue(blocks_entire_box(origin,target.corners,[box("b",(5.,0.,0.), (5.,4.,5.))]))
        self.assertFalse(blocks_entire_box(origin,target.corners,[box("b",(15.,0.,0.), (5.,4.,5.))]))
        self.assertFalse(blocks_entire_box(origin,target.corners,[box("b",(5.,1.,0.), (1.,1.,1.))]))

    def test_free_support_requires_independent_rings_and_no_endpoint_in_body(self):
        target = box("t")
        pts = np.array([[20,-0.2,-0.5],[20,0.1,0.0],[20,0.1,0.5]])
        self.assertTrue(vacancy_supported(target,np.zeros(3),pts,np.array([0,0,4])))
        self.assertFalse(vacancy_supported(target,np.zeros(3),pts,np.array([0,0,0])))
        self.assertFalse(vacancy_supported(target,np.zeros(3),np.vstack((pts,[10.,0.,0.])),np.array([0,0,4,8])))
        self.assertFalse(vacancy_supported(target,np.zeros(3),np.vstack((pts,[5.,0.,0.])),np.array([0,0,4,8])))
        self.assertFalse(vacancy_supported(target,np.zeros(3),np.empty((0,3)),np.empty(0)))

    def test_dead_sector_is_vehicle_forward_and_requires_full_box(self):
        target = box("t")
        self.assertTrue(in_dead_sector(target.corners,np.zeros(3),np.eye(3),30.))
        self.assertFalse(in_dead_sector(target.corners,np.zeros(3),np.eye(3),None))
        self.assertFalse(in_dead_sector(target.corners+[0.,6.,0.],np.zeros(3),np.eye(3),30.))

    def test_next_frame_candidate_crossing_is_rejected(self):
        from types import SimpleNamespace
        old = box("i", (10., 0., 0.))
        now = SimpleNamespace(by_id={"i":box("i",(13.,0.,0.)), "j":box("j",(10.,-4.,0.))})
        end = SimpleNamespace(by_id={"i":box("i",(15.,0.,0.)), "j":box("j",(10.,4.,0.))})
        self.assertFalse(clear_at_following_keyframe(old,now,end,"i"))
        end.by_id["j"] = box("j",(10.,-4.,0.))
        self.assertTrue(clear_at_following_keyframe(old,now,end,"i"))
        self.assertFalse(clear_at_following_keyframe(old,now,None,"i"))

    def test_missing_future_scan_unavailable(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            s = IndependentStates.__new__(IndependentStates)
            s.root = Path(tmp)
            s.packets = {"now":{"sensors":{"LIDAR_TOP":{"sample_data_token":"x"}}}}
            s.sample_data = {"x":{"next":"y","timestamp":0}, "y":{"next":"z","timestamp":50_000,
                              "is_key_frame":False, "filename":"missing.bin"}}
            self.assertEqual(s._future_pair("now"), ("missing_scan_file", ()))

    def test_current_annotation_gone_does_not_make_B(self):
        # Only GT disappearance is available. No LiDAR evidence may be requested.
        s = IndependentStates.__new__(IndependentStates)
        s.packets = {t:{"scene_token":"s","timestamp_us":i} for i,t in enumerate(["a","b"])}
        a, b = Frame.__new__(Frame), Frame.__new__(Frame)
        a.eligible, b.eligible = {"x":box("x")}, {}
        s.frames = {"a":a, "b":b}
        out = s.classify("a","b")
        self.assertEqual((out["A"],out["B"],out["B_gt_only"]), (set(),{},{}))
        with self.assertRaises(ValueError):
            s.classify("b","a")
