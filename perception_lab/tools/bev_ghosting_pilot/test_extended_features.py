import unittest
try:
    import torch
except ImportError:
    torch = None
import numpy as np

from extended_features import FeatureHistory, Proposals, capture_baseline


def proposals(rows=(), velocity=0., score=.8):
    n = len(rows)
    return Proposals(np.asarray(rows, dtype=float).reshape(-1, 7),
                     np.tile([velocity, 0.], (n, 1)), np.full(n, score),
                     tuple("pedestrian" for _ in rows))


BOX = [8.5, .5, 0., 2., 2., 2., 0.]
SECTOR = np.array([[1.,1.,0.,0.], [0.,0.,1.,0.], [1.,0.,0.,0.], [0.,0.,0.,1.]])
NO_RAYS = np.empty((0,5))


@unittest.skipIf(torch is None, "requires CPU or GPU PyTorch")
class TestFeatureHistory(unittest.TestCase):
    def tick(self, history, step, detections, value, *, pts=NO_RAYS, event="e", time=None):
        stamp = (1000000 + 500000 * step) if time is None else time
        features = (torch.full((1,2,16,8), float(value)) if np.isscalar(value) else value)
        return history.step(event_id=event, step=step, token=event+str(step), timestamp_us=stamp,
                            lidar_us=stamp, oldest_raw_us=stamp-300000, pose=np.eye(4),
                            feature=features, proposals=detections, points=pts,
                            point_range=[0,-4,-2,16,4,2], projection=SECTOR, width=2.)

    def test_anchor_at_third_blind_frame_and_independent_event(self):
        h = FeatureHistory()
        anchor = torch.full((1,2,16,8), 8.)
        c,d,t = self.tick(h,0,proposals([BOX]),anchor)
        self.assertIs(c,d)
        self.assertIs(c,anchor)
        anchor.fill_(999.)  # caller cannot modify the cached measurement
        c1,_,_ = self.tick(h,1,proposals(),0.)
        self.tick(h,2,proposals(),0.)
        c3,d3,t = self.tick(h,3,proposals(),0.)
        self.assertEqual(t["used_tokens"],["e0"])
        self.assertAlmostEqual(t["source_frames"][0]["oldest_raw_age_s"],1.8)
        self.assertEqual(t["source_frames"][0]["sample_age_s"],1.5)
        self.assertTrue(c3.max() < c1.max() < 4)
        self.assertTrue(c3.max() > 0)
        self.assertIs(c3,d3)
        c,_,t = self.tick(h,0,proposals(),2.,event="new")
        self.assertEqual(t["eligible_tokens"],[])
        c,_,t = self.tick(h,1,proposals(),2.,event="new")
        self.assertTrue(torch.all(c == 2.))
        self.assertEqual(t["used_history_cells"],0)

    def test_softening_returns_mass_to_live_branch_and_leaves_rest_untouched(self):
        h = FeatureHistory()
        self.tick(h,0,proposals([BOX]),9.)
        pts = np.array([[17.,1.+sy*.7,sz*.7,1.,j] for j,(sy,sz) in
                        enumerate([(-1,-1),(-1,1),(1,-1),(1,1)])])
        c,d,t = self.tick(h,1,proposals(),1.,pts=pts)
        self.assertGreater(t["softened_history_cells"],0)
        self.assertTrue(1 < d.max() < c.max() < 5.)
        self.assertEqual(c[0,0,0,0].item(),1.)
        self.assertEqual(d[0,0,0,0].item(),1.)
        self.assertEqual(t["source_frames"][0]["evidence"][0]["evidence"],"core_clear")

    def test_velocity_warp_changes_location_and_uses_local_footprints(self):
        h = FeatureHistory()
        native = torch.zeros((1,2,16,8))
        native[:,:,8,4] = 8.
        self.tick(h,0,proposals([BOX],velocity=4.),native)
        c,_,_ = self.tick(h,1,proposals(),0.)
        self.assertGreater(c[0,0,10,4],0.)
        self.assertEqual(c[0,0,8,4].item(),0.)

    def test_earliest_older_than_horizon_evicted(self):
        h = FeatureHistory(horizon_s=1.5)
        self.tick(h,0,proposals([BOX]),9.)
        self.tick(h,1,proposals(),0.)
        self.tick(h,2,proposals(),0.)
        _,_,at = self.tick(h,3,proposals(),0.,time=2500000)
        self.assertIn("e0",at["used_tokens"])
        c,_,after = self.tick(h,4,proposals(),0.,time=2500001)
        self.assertNotIn("e0",after["eligible_tokens"])
        self.assertEqual(c.max(),0.)

    def test_repeated_source_is_normalized_and_no_repaired_cache(self):
        h = FeatureHistory()
        self.tick(h,0,proposals([BOX]),10.)
        self.tick(h,1,proposals([BOX]),10.)
        c,d,trace = self.tick(h,2,proposals(),0.)
        self.assertEqual(trace["used_tokens"],["e0","e1"])
        q = .8 * 2 ** (-.5/2.)
        self.assertAlmostEqual(c.max().item(),10.*q/(1.+q),places=5)
        self.assertIs(c,d)
        # Repaired maps at t=1 and t=2 must not create an unbounded memory.
        c,_,_ = self.tick(h,3,proposals(),0.,time=3900000)
        self.assertEqual(c.max(),0.)

    def test_native_hook_removal_even_on_failure(self):
        class Host(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.decoder = torch.nn.ModuleDict({"backbone": torch.nn.Identity()})
            def forward(self, x, fail=False):
                y = self.decoder["backbone"](x)
                if fail:
                    raise ValueError("forced failure")
                return [y]
        host = Host()
        x = torch.ones((1,1,2,2))
        pred,raw = capture_baseline(host,{"x": x})
        pred.zero_()
        self.assertTrue(torch.all(raw == 1.))
        with self.assertRaises(ValueError):
            capture_baseline(host,{"x": x, "fail": True})
        self.assertEqual(len(host.decoder["backbone"]._forward_pre_hooks),0)


if __name__ == "__main__":
    unittest.main()
