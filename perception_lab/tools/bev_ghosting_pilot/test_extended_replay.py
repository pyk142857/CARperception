import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from evaluate import CLASSES, Item
from extended_replay import Frame, candidates, validate_model, variants


class ReplayProtocolTest(unittest.TestCase):
    @staticmethod
    def frame(token, t, items):
        geometry = {
            p.key:(np.array([1,0,0]), [0.5,1.,1.5]) for p in items
        }
        ctx = SimpleNamespace(
            velocity_xy={p.key:np.array([2.,0.,0.]) for p in items},
            box_geometry=geometry,world_to_lidar=np.eye(4),
            item=lambda k,xyz,s:Item(k, tuple(xyz),s))
        return Frame({"sample_token":token, "timestamp_us":int(t*1e6)},ctx,
                     {c:(items if c=="pedestrian" else []) for c in CLASSES})

    def test_oldest_anchor_propagates_on_third_blind_step_with_actual_clock(self):
        anchor = self.frame("a",0.,[Item("a_0",(4.,0.,0.),.8)])
        empty = self.frame("b1",.5,[])
        now = self.frame("b3",1.6,[])
        _, carried,sources,live = candidates(now,[anchor,empty],"pedestrian",2.,.2,2.)
        self.assertEqual(len(carried),1)
        self.assertAlmostEqual(carried[0].xyz[0],7.2)
        self.assertAlmostEqual(sources["a_0"][1],1.6)
        self.assertIn("a",live)
        self.assertEqual(candidates(now,[anchor],"pedestrian",1.5,.2,2.)[1],[])

    def test_current_and_newer_raw_observations_take_precedence(self):
        a = self.frame("a",0.,[Item("a_0",(4.,0.,0.),.8)])
        new = self.frame("new",1.,[Item("new_0",(6.,0.,0.),.8)])
        now = self.frame("now",1.5,[])
        self.assertEqual([p.key for p in candidates(now,[a,new],"pedestrian",2.,.2,2.)[1]],["new_0"])
        now = self.frame("now",1.5,[Item("now_0",(7.,0.,0.),.7)])
        self.assertEqual(candidates(now,[a,new],"pedestrian",2.,.2,2.)[1],[])

    def test_soft_only_rescores_history(self):
        a = self.frame("a",0.,[Item("a_0",(7.,0.,0.),.4)])
        cur = self.frame("now",1.,[Item("now_0",(1.,0.,0.),.9)])
        with patch("extended_replay.ray_weights",return_value=[{"geometry_weight":.5}]):
            result,_ = variants(cur,[a],np.empty((0,5)),2.,.2,2.)
        rows,_,_=result["pedestrian"]
        self.assertEqual(rows["current"], rows["velocity_soft"])
        self.assertEqual(len(rows["velocity"]),2)

    def test_clean_only_json_cannot_be_reported_as_faulted(self):
        tokens = [{"sample_token":str(j),"scene_token":"s"} for j in range(4)]
        event = {p["sample_token"]:{"anchor_token":"0","step":step,"phase":"blind" if step else "clean",
                                     "scene_token":"s"} for step,p in enumerate(tokens)}
        data={"results":{x:[] for x in event}, "replay":{"condition":"front-black","protocol":"one_clean_three_blind_v1",
                                                        "source":"BEVFusion_native_forward","event_frames":event}}
        self.assertEqual(validate_model(data,[tokens])["condition"],"front-black")
        event["2"]["phase"]="clean"
        with self.assertRaises(ValueError): validate_model(data,[tokens])
        with self.assertRaises(ValueError): validate_model({"results":{}},[tokens])


if __name__ == "__main__":
    unittest.main()
