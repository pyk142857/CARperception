import unittest

import numpy as np

from soft_history import age_weight, propagate_xyz, ray_weights


BOX = np.array([10., 0., 0., 2., 2., 2., 0.])


def beams(offset, end=20., center_range=10.):
    # Intersections at x=center_range cover all four quadrants.
    return np.array([[end, sy * offset * end / center_range, sz * offset * end / center_range, 1., ring]
                     for ring, (sy, sz) in enumerate([(-1,-1), (-1,1), (1,-1), (1,1)])])


def verify(points, box=BOX, cls="bicycle", age=0.5):
    return ray_weights(points, [box], [cls], [age])[0]


class TestSoftHistory(unittest.TestCase):
    def test_age_and_source_inertial_propagation(self):
        xyz = [1., 2., 3.]
        np.testing.assert_allclose(propagate_xyz(xyz, [3., -1.], 2.), [7., 0., 3.])
        self.assertEqual(xyz, [1., 2., 3.])
        self.assertEqual(age_weight(0.), 1.)
        self.assertAlmostEqual(age_weight(2.), .5)
        self.assertGreater(age_weight(0.5), age_weight(1.5))

    def test_central_volume_receives_larger_soft_penalty_than_edge(self):
        center = verify(beams(.35))
        edge = verify(beams(.86))
        self.assertEqual(center["evidence"], "core_clear")
        self.assertEqual(edge["evidence"], "edge_clear")
        self.assertGreater(center["geometry_weight"], 0.)
        self.assertLess(center["geometry_weight"], edge["geometry_weight"])
        self.assertLess(edge["geometry_weight"], 1.)
        # Offset 0.50 is outside a cuboid with 30% side lengths but inside
        # the specified central 30% volume (each side scales by cbrt(.30)).
        self.assertEqual(verify(beams(.50))["evidence"], "core_clear")

    def test_unobserved_blocked_and_occupied_evidence_preserve_age_decay(self):
        for points in (np.empty((0,5)), beams(.35, end=5.), beams(.35, end=10.)):
            self.assertEqual(verify(points)["geometry_weight"], 1.)
        mixed = np.vstack([beams(.35), [9.7, .8, .1, 1., 8.]])
        self.assertEqual(verify(mixed)["geometry_weight"], 1.)

    def test_class_range_and_age_tolerance(self):
        near = verify(beams(.35))
        far_box = BOX.copy()
        far_box[0] = 30.
        far = verify(beams(.35, end=50., center_range=30.), far_box)
        self.assertEqual(far["evidence"], "core_clear")
        self.assertGreater(far["geometry_weight"], near["geometry_weight"])
        self.assertGreater(verify(beams(.35), cls="pedestrian")["geometry_weight"], near["geometry_weight"])
        self.assertGreater(verify(beams(.35), age=2.)["geometry_weight"], near["geometry_weight"])

    def test_no_doubling_duplicate_beams_and_no_empty_history(self):
        rays = beams(.35)[:1]
        self.assertEqual(verify(np.repeat(rays, 10, axis=0))["geometry_weight"], 1.)
        self.assertEqual(ray_weights(rays, [], [], []), [])

    def test_invalid_sensor_input_and_invalid_age(self):
        with self.assertRaises(ValueError):
            verify(np.array([[1,2,3,4,.3]]))
        with self.assertRaises(ValueError):
            age_weight(-.01)
        with self.assertRaises(ValueError):
            propagate_xyz([0., 0., 0.], [np.nan, 0.], 1.)
        with self.assertRaises(ValueError):
            ray_weights(beams(.35), [BOX], [], [])


if __name__ == "__main__":
    unittest.main()
