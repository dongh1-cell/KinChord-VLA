"""Offline preflight. All command/force fixtures are synthetic."""
import unittest
import numpy as np
from augment96 import MAPS, WARM, base, retime, window, exit_metrics


class TestAugment96(unittest.TestCase):
    def test_train_only(self):
        self.assertEqual(len(base.train_groups(list(range(40)))),40)
        for bad in ([40],[45],[-1],[0,0]):
            with self.assertRaises(ValueError):
                base.train_groups(bad)

    def test_retime(self):
        u=np.repeat(np.arange(1-WARM,81,dtype=float)[:,None],7,axis=1)
        for mode,step72 in (("pressed",66),("rim",76)):
            v=retime(u,mode)
            np.testing.assert_array_equal(v[:63],u[WARM:WARM+63])
            np.testing.assert_array_equal(v[:,6],u[WARM:,6])
            np.testing.assert_array_equal(v[-1],u[-1])
            self.assertEqual(v[71,0],step72)
            self.assertTrue(np.all(np.diff(v[:,0])>=0))

    def test_no_prefix_or_padded_targets(self):
        row=dict(task="drawer",accepted=True,eligible=True,group=22,split="train",supervised_anchors=[72])
        self.assertEqual(window(row,72)["mask"],[1]*8+[0]*12)
        for patch,t in (({},60),({"split":"val"},72),({"group":40},72),
                        ({"accepted":False},72),({"eligible":False},72),({"supervised_anchors":[60,72]},60)):
            with self.assertRaises(ValueError):
                window(dict(row,**patch),t)
        for p in base.PEAKS:
            air=dict(row,task="brake",peak=p,supervised_anchors=[p,p+12])
            for t in (p,p+12):
                self.assertEqual(window(air,t)["valid_steps"],20)

    def test_contact_and_clearance(self):
        d=dict(tip=np.zeros((WARM+81,3)),origin=np.zeros(3),force500=np.zeros(((WARM+80)*25,3)))
        score=dict(success=True,disengaged=True,endpoint_mm=.2)
        def ok(mode):
            return exit_metrics(d,mode,score)["eligible"]
        d["tip"][-1,2]=.020
        self.assertTrue(ok("rim"))
        self.assertFalse(ok("pressed"))
        d["tip"][WARM+72,2]=-.009
        d["force500"][(WARM+71)*25:(WARM+72)*25,0]=.15
        self.assertTrue(ok("pressed"))
        self.assertFalse(ok("rim"))
        d["force500"][-50:-25,0]=.05
        self.assertFalse(ok("pressed"))
        d["force500"][-50:-25,0]=0.
        d["tip"][-1,2]=.010
        self.assertFalse(ok("pressed"))
        d["tip"][-1,2]=.020
        score["endpoint_mm"]=3.
        self.assertFalse(ok("pressed"))


if __name__=="__main__":
    unittest.main()
