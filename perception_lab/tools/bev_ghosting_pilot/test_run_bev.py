"""Host-independent identity, causal geometry and center-convention regressions."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from run_bev import as_mit_bottom_box, blend_history, history_proposals, support_geometry, footprint_owners


class Boxes:
    def __init__(self, tensor):
        self.tensor = tensor

    def clone(self):
        return Boxes(self.tensor.clone())


class ReplayGeometry(unittest.TestCase):
    def setUp(self):
        # Nonsquare B,C,X,Y with one-metre spacing, to expose swapped axes.
        self.img = torch.arange(35, dtype=torch.float32).reshape(1, 1, 5, 7)
        self.extent = [-2.5, -3.5, -1, 2.5, 3.5, 1]
        self.project = np.zeros((4, 4))
        self.project[0, 3] = 1.
        self.project[2, 3] = 1.

    def warp(self, t):
        return support_geometry(self.img, self.extent, t, self.project, 2)

    def test_identity(self):
        image, mask, x, y = self.warp(np.eye(4))
        torch.testing.assert_close(image, self.img)
        self.assertTrue(mask.all())
        np.testing.assert_equal(x, [-2, -1, 0, 1, 2])
        np.testing.assert_equal(y, [-3, -2, -1, 0, 1, 2, 3])

    def test_ego_translation_one_cell(self):
        for axis in (0, 1):
            t = np.eye(4)
            t[axis, 3] = 1
            image, mask, _, _ = self.warp(t)
            np.testing.assert_equal(mask.take(0, axis=axis), False)
            self.assertTrue(mask.take(1, axis=axis).all())
            actual = image.narrow(axis+2, 1, image.shape[axis+2]-1)
            expected = self.img.narrow(axis+2, 0, image.shape[axis+2]-1)
            torch.testing.assert_close(actual, expected)

    def test_quarter_turn_and_old_detection_orientation(self):
        t = np.eye(4)
        t[:2, :2] = [[0, -1], [1, 0]]
        image, _, _, _ = self.warp(t)
        # Previous (1,0) appears now at (0,1).
        self.assertAlmostEqual(float(image[0, 0, 2, 4]), float(self.img[0, 0, 3, 3]), places=4)
        box = SimpleNamespace(center=np.array([1., 0., 2.]), wlh=[1., 3., 2.],
                              orientation=SimpleNamespace(rotation_matrix=np.eye(3)), score=.8, velocity=[1., 0., 0.])
        module = SimpleNamespace(output_to_nusc_box=lambda _: [box])
        with patch.dict("sys.modules", {"mmdet3d.datasets.nuscenes_dataset": module}):
            predicted, velocity, _ = history_proposals({}, t, .1)
        np.testing.assert_allclose(predicted, [[0., 1., 2., 3., 1., 2., np.pi/2]])
        np.testing.assert_allclose(velocity, [[0,1]])

    def test_off_grid_and_history_only_veto(self):
        t = np.eye(4)
        t[0, 3] = 100.
        _, mask, _, _ = self.warp(t)
        self.assertFalse(mask.any())
        allowed = np.zeros((5, 7), dtype=bool)
        allowed[1, 2:4] = True
        veto = np.zeros_like(allowed)
        veto[1, 2] = True
        current = self.img + 1000
        c = blend_history(current, self.img, allowed)
        d = blend_history(current, self.img, allowed & ~veto)
        self.assertTrue(torch.equal(c[:, :, ~allowed], current[:, :, ~allowed]))
        self.assertEqual(float(d[0, 0, 1, 2]), float(current[0, 0, 1, 2]))
        self.assertEqual(float(d[0, 0, 1, 3]), float(c[0, 0, 1, 3]))
        self.assertEqual(float(c[0, 0, 1, 3]), float(self.img[0, 0, 1, 3])+500.)

    def test_velocity_control_advects_and_vacates_old_support(self):
        old = np.array([[0., 0., 0., .9, .9, 1., 0.]])
        new = old.copy()
        new[0, 1] += 1.
        image, mask, _, _ = support_geometry(self.img, self.extent, np.eye(4), self.project, 2,
                                             (old, new, np.array([.8])))
        self.assertFalse(mask[2, 3])   # Old center now receives only current evidence.
        self.assertTrue(mask[2, 4])
        self.assertAlmostEqual(float(image[0, 0, 2, 4]), float(self.img[0, 0, 2, 3]), places=4)
        self.assertAlmostEqual(float(image[0, 0, 0, 0]), float(self.img[0, 0, 0, 0]), places=4)
        static, valid, _, _ = support_geometry(self.img, self.extent, np.eye(4), self.project, 2,
                                               (old, old, np.array([.8])))
        torch.testing.assert_close(static, self.img)
        self.assertTrue(valid.all())

    def test_foreground_overlap_priority(self):
        x, y = np.meshgrid(np.arange(-1, 2), np.arange(-1, 2), indexing="ij")
        boxes = np.array([[0,0,0,1,1,1,0],[0,0,0,1,1,1,0]], dtype=float)
        self.assertEqual(footprint_owners(x,y,boxes,np.array([.5, .7]))[1,1], 1)
        self.assertEqual(footprint_owners(x,y,boxes,np.array([.7, .7]))[1,1], 0)

    def test_native_center_correction(self):
        original = {"boxes_3d": Boxes(torch.tensor([[1., 2., 3., 1., 1., 2., 0.]]))}
        center = as_mit_bottom_box(original, "native-center")["boxes_3d"].tensor
        self.assertEqual(float(center[0, 2] + center[0, 5]/2), 3.)
        self.assertEqual(float(original["boxes_3d"].tensor[0, 2]), 3.)
        self.assertIs(as_mit_bottom_box(original, "native-bottom"), original)


if __name__ == "__main__":
    unittest.main()
