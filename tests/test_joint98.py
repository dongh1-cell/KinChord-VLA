"""Check the published F comparison without a GPU, model, or training data."""
import json
from pathlib import Path
import unittest

from scripts.joint98 import early98


ROOT = Path(__file__).resolve().parents[1]


def snapshot():
    return json.loads((ROOT / "docs/results/joint98-100.json").read_bytes())


class TestJoint98(unittest.TestCase):
    def test_published_metrics(self):
        data = snapshot()
        results = early98.rows(data, 100)
        self.assertEqual([round(r["difference_pct"], 2) for r in results], [-3.24, -1.84, -28.61])
        table = early98.table(results, 100)
        self.assertIn(table, (ROOT / "docs/progress.md").read_text(encoding="utf-8"))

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
