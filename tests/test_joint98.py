"""Check the published F comparison without a GPU, model, or training data."""
import json
from pathlib import Path
import unittest

from scripts.joint98 import early98


ROOT = Path(__file__).resolve().parents[1]


def snapshot(step=100):
    return json.loads((ROOT / f"docs/results/joint98-{step}.json").read_bytes())


class TestJoint98(unittest.TestCase):
    def test_published_metrics(self):
        progress = (ROOT / "docs/progress.md").read_text(encoding="utf-8")
        for step, expected in [(100, [-3.24, -1.84, -28.61]), (5760, [-0.69, -30.14, -42.48])]:
            with self.subTest(step=step):
                results = early98.rows(snapshot(step), step)
                self.assertEqual([round(r["difference_pct"], 2) for r in results], expected)
                self.assertIn(early98.table(results, step), progress)

    def test_first_epoch_continues_published_runs(self):
        start, epoch = snapshot(), snapshot(5760)
        for side in ("old", "new"):
            self.assertEqual(epoch[side]["init"], start[side]["init"])
            self.assertEqual(epoch[side]["validation"][:-1], start[side]["validation"])
            self.assertEqual(epoch[side]["validation"][-1]["step"], 5760)
            self.assertGreaterEqual(epoch[side]["step"], epoch[side]["checkpoint"])

    def test_same_profile_as_four_gpu_reference(self):
        from route_a.queue94 import profile

        ref = json.loads((ROOT / "scripts/joint98/original94.json").read_bytes())
        self.assertEqual(ref["plans"]["4"]["F"], profile("F", 4))
        self.assertEqual(ref["weights"]["physics"], snapshot()["old"]["init"])

    def test_reject_unpaired_data(self):
        for field, value in [("logged_batches_matched", 0), ("shared_config_match", False)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                early98.rows(dict(snapshot(), **{field: value}), 100)
        for field, value in [("params", "partial"), ("init", snapshot()["old"]["init"]),
                             ("checkpoint", 5)]:
            data = snapshot()
            data["new"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                early98.rows(data, 100)

    def test_reject_incomplete_validation(self):
        for field, value in [("windows", 239), ("step", 0), ("step", 101),
                             ("actuator_mae_nm", float("nan"))]:
            data = snapshot()
            data["old"]["validation"][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                early98.rows(data, 100)


if __name__ == "__main__":
    unittest.main()
