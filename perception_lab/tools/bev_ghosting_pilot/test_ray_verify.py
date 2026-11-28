"""Known geometry examples exercising current-sweep gating; no trained model."""
import unittest
import numpy as np

from ray_verify import history_veto_mask, verify_history_boxes


BOX = np.array([[10.0, 0.0, -0.8, 1.2, 1.0, 1.8, 0.4]])


def beams():
    return np.array([[20., y * 2., z * 2., 32., ring]
                     for z, ring in [(-1.2, 6), (-0.4, 8)]
                     for y in [-0.3, 0.3]])


class VerificationTest(unittest.TestCase):
    def decision(self, points):
        return verify_history_boxes(points, BOX)[0]

    def test_distributed_returns_and_overlapping_protection(self):
        d = self.decision(beams())
        self.assertEqual(d['state'], 'contradicted')
        self.assertEqual(d['covered_quadrants'], 4)
        xs, ys = np.array([10., 15.]), np.array([0., 5., 10.])
        mask = history_veto_mask(BOX, [d], xs, ys)
        self.assertEqual(mask.shape, (2, 3))
        self.assertTrue(mask[0, 0])
        mask = history_veto_mask(np.repeat(BOX, 2, axis=0), [d, {'state':'unknown'}], xs, ys)
        self.assertFalse(mask.any())

    def test_true_hit_takes_priority(self):
        p = np.vstack((beams(), [10., 0., -0.8, 20., 7.]))
        self.assertEqual(self.decision(p)['state'], 'supported')

    def test_no_measurement_is_unknown(self):
        self.assertEqual(self.decision(np.empty((0, 5)))['state'], 'unknown')
        self.assertEqual(verify_history_boxes(beams(), []), [])

    def test_beams_above_candidate_do_not_clear_it(self):
        p = beams()
        p[:, 2] += 8.
        self.assertEqual(self.decision(p)['passing_rays'], 0)
        self.assertEqual(self.decision(p)['state'], 'unknown')

    def test_one_ring_or_repeated_beam_cannot_clear(self):
        rows = beams()
        rows[:, 4] = 3
        self.assertEqual(self.decision(rows)['state'], 'unknown')
        self.assertEqual(self.decision(np.repeat(beams()[:1], 10, axis=0))['passing_rays'], 1)

    def test_foreground_occluder_blocks_clear_claim(self):
        rows = np.vstack((beams(), [4., 0., -.32, 30., 7.]))
        self.assertEqual(self.decision(rows)['reason'], 'occluded_ray')

    def test_nearer_return_on_same_ray_wins(self):
        p = beams()
        near = p[:1].copy()
        near[:, :3] *= 0.2
        d = self.decision(np.vstack((near, p)))
        self.assertEqual(d['passing_rays'], 3)
        self.assertEqual(d['blocked_rays'], 1)
        self.assertEqual(d['state'], 'unknown')

    def test_coordinate_rotation_consistency(self):
        b, p = BOX.copy(), beams()
        angle = np.pi - 0.02
        rot = np.array([[np.cos(angle), -np.sin(angle)],
                        [np.sin(angle), np.cos(angle)]])
        b[:, :2] = b[:, :2] @ rot.T
        b[:, 6] += angle
        p[:, :2] = p[:, :2] @ rot.T
        self.assertEqual(verify_history_boxes(p, b)[0], self.decision(beams()))

    def test_time_lag_column_is_rejected(self):
        p = beams()
        p[0, 4] = -.1
        with self.assertRaises(ValueError):
            self.decision(p)


if __name__ == '__main__':
    unittest.main()
