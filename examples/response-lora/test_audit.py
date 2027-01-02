import hashlib
import json
import unittest

from audit import audit
from evaluate import metrics


class AuditTests(unittest.TestCase):
    def setUp(self):
        rows = [{"id": k, "user": k, "label": k, "group": "test"} for k in "ab"]
        self.raw = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
        scores = {
            key: dict.fromkeys(["all", "group/test"], metrics("ab", k * 2, ["a", "b"]))
            for key, k in [("base", "a"), ("adapter", "b")]
        }
        self.report = {
            "labels": ["a", "b"],
            "metrics": scores,
            "eval_sha256": hashlib.sha256(self.raw).hexdigest(),
            "predictions": [{"id": k, "base": "a", "adapter": "b"} for k in "ab"],
        }

    def test_equal_totals_hide_regressions(self):
        result = audit(self.raw, self.report)
        self.assertEqual(
            result["group/test"],
            {"gained": 1, "lost": 1, "both_wrong": 0, "both_correct": 0},
        )

    def test_drift(self):
        with self.assertRaises(ValueError):
            audit(self.raw + b" ", self.report)
        self.report["predictions"].reverse()
        with self.assertRaises(ValueError):
            audit(self.raw, self.report)
        self.report["predictions"].pop()
        with self.assertRaises(ValueError):
            audit(self.raw, self.report)

    def test_bad_metrics(self):
        self.report["metrics"]["base"]["all"]["correct"] = 0
        with self.assertRaises(ValueError):
            audit(self.raw, self.report)
