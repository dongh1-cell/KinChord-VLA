"""CPU-only invariants for late recovery. No model imports or updates."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from route_a.late95 import PEAKS, WARM, commands, envelope, metrics, read_arrays, train_groups
from route_a.audit_late95 import windows


class TestLateRecovery(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(train_groups([39, 0]), [0, 39])
        for bad in ([], [0, 0], [-1], [40], [45], [True]):
            with self.assertRaises(ValueError):
                train_groups(bad)

    def test_timing_and_symmetry(self):
        ref = np.ones((80 + WARM, 7))
        p = dict(delta_rad=[.01]*6)
        for peak in PEAKS:
            w = envelope(peak)
            self.assertEqual(int(w.argmax())+1, peak)
            self.assertEqual(w[peak-1], 1.)
            self.assertTrue(np.all(np.diff(w[peak-1:]) <= 0))
            a, b = [commands(ref, p, peak, s) for s in [-1, 1]]
            np.testing.assert_allclose((a+b)/2, ref[WARM:])
            np.testing.assert_array_equal(a[:, 6], ref[WARM:, 6])
            np.testing.assert_array_equal(a[:peak-8], b[:peak-8])
            np.testing.assert_array_equal(a[peak+7:], b[peak+7:])
            self.assertTrue(np.all(ref == 1))

    def test_sustained_tail_and_task_gate(self):
        a = dict(tcp=np.zeros((91, 3)))
        b = dict(tcp=np.zeros((91, 3)))
        p = dict(axis=[1, 0, 0], target_mm=6)
        b["tcp"][WARM+48, 0] = .006
        def good(sign=1, ok=True):
            return metrics(b, a, p, 48, sign, dict(success=ok))["eligible"]
        self.assertTrue(good())
        self.assertFalse(good(-1))
        self.assertFalse(good(ok=False))
        b["tcp"][-1, 2] = .00051
        self.assertFalse(good())

    def test_only_two_suffix_windows(self):
        row = dict(group=0, split="train", id="a", accepted=True, eligible=True,
                   peak=48, supervised_anchors=[48, 60])
        self.assertEqual(windows(row), [("a", 48), ("a", 60)])
        self.assertEqual(windows(dict(row, supervised_anchors=[])), [])
        for patch in (dict(supervised_anchors=[36, 48]), dict(split="val"), dict(group=40),
                      dict(accepted=False), dict(eligible=False), dict(peak=36)):
            with self.assertRaises(ValueError):
                windows(dict(row, **patch))

    def test_reject_modified_source(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"source.npz"
            f.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Changed data"):
                read_arrays(f, "0"*64)


if __name__ == "__main__":
    unittest.main()
