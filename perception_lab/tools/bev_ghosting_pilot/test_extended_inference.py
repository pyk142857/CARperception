import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from extended_inference import camera_audit, gate_points, index_frames, mini_manifest, oldest_observation


class FakeData:
    def __init__(self, counts):
        self.scene = []
        self.samples = {}
        for number, count in enumerate(counts):
            name = f"s{number}"
            self.scene.append(dict(token=name, name=name, first_sample_token=name+"-0", nbr_samples=count))
            for i in range(count):
                token = f"{name}-{i}"
                self.samples[token] = dict(scene_token=name, timestamp=500000*i,
                                           prev=f"{name}-{i-1}" if i else "",
                                           next=f"{name}-{i+1}" if i+1 < count else "")

    def get(self, table, token):
        assert table == "sample"
        return self.samples[token]


class ExtendedInputTest(unittest.TestCase):
    def test_no_overlap_and_no_partial_window(self):
        with patch("nuscenes.utils.splits.create_splits_scenes", return_value={"mini_val": ["s0", "s1"]}):
            manifest = mini_manifest(FakeData([40, 41]))
        frames = index_frames(manifest)
        self.assertEqual(len(frames), 80)
        self.assertEqual(sum(row["phase"] == "blind" for row in frames.values()), 60)
        self.assertEqual(frames["s0-7"]["anchor_token"], "s0-4")
        self.assertEqual(frames["s1-0"]["step"], 0)
        self.assertEqual(manifest["discarded_trailing_samples"]["s1"], ["s1-40"])

    def test_camera_injection_all_other_views_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            cams = {}
            for j, name in enumerate(["CAM_BACK", "CAM_FRONT", "CAM_FRONT_LEFT"]):
                filename = Path(tmp)/(name + ".png")
                Image.new("RGB", (8, 8), (j + 10, 80, 77)).save(filename)
                cams[name] = {"data_path": str(filename)}
            self.assertEqual(camera_audit({"cams": cams}, "blind"), 3)
            self.assertEqual(camera_audit({"cams": cams}, "clean"), 3)

    def test_input_horizon_includes_sweeps_and_excludes_faulted_front(self):
        info = dict(lidar_timestamp=110, cams={"CAM_FRONT": {"timestamp": 45},
                                                "CAM_BACK": {"timestamp": 95}},
                    sweeps=[{"timestamp": 70}, {"timestamp": 60}])
        self.assertEqual(oldest_observation(info, "clean"), 45)
        self.assertEqual(oldest_observation(info, "blind"), 60)

    def test_gate_excludes_held_rings_without_removing_detector_returns(self):
        raw = np.column_stack([np.ones((32, 4)), np.arange(32)]).astype("float32")
        data = raw.copy()
        gate = gate_points(raw)
        self.assertEqual(len(gate), 24)
        self.assertTrue((gate[:, 4] % 4 != 0).all())
        np.testing.assert_array_equal(raw, data)
        raw[0,4] = .5
        with self.assertRaises(ValueError):
            gate_points(raw)


if __name__ == "__main__":
    unittest.main()
