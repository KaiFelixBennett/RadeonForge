import unittest

from router import validate


class InputTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"text": str(i), "label": c} for i, c in enumerate("ababab")]

    def test_overlap(self):
        self.rows[-1]["text"] = " 0 "
        with self.assertRaises(ValueError):
            validate(self.rows, 4)

    def test_missing_class(self):
        with self.assertRaises(ValueError):
            validate(self.rows, 5)

    def test_valid(self):
        validate(self.rows, 4)


class FeatureTests(unittest.TestCase):
    def test_bad_cache(self):
        import numpy as np

        from router import check

        for x in (np.zeros((2, 2)), np.array([[np.nan, 1], [0, 1]]), np.eye(3)):
            with self.assertRaises(ValueError):
                check(x, 2)

    def test_compare_and_reject_reorder(self):
        import json
        import tempfile
        from argparse import Namespace
        from pathlib import Path

        import numpy as np

        from router import compare, digest, read_cache

        texts = list(map(str, range(12)))
        rows = [{"text": t, "label": "AB"[i % 2]} for i, t in enumerate(texts)]
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(
                output=Path(tmp) / "scores.json", cache=Path(tmp) / "features.npz"
            )
            np.savez(
                args.cache,
                x=np.tile(np.eye(2), (6, 1)),
                inputs=digest(texts),
                encoder="fake",
                revision="1",
            )
            with self.assertRaises(ValueError):
                read_cache(args.cache, texts[::-1])
            compare(args, rows, 10)
            r = json.loads(args.output.read_text())
            self.assertEqual(r["dev"]["correct"], 2)
            self.assertEqual(r["cv"]["linear"]["n"], 10)
            self.assertEqual(r["selected"], "linear")
            args.baseline = args.cache
            args.output = Path(tmp) / "paired.json"
            compare(args, rows, 10)
            both = json.loads(args.output.read_text())
            self.assertEqual(both["dev"], r["dev"])
            self.assertEqual(both["paired"]["total"]["both_correct"], 2)
            args.output = Path(tmp) / "bad.json"
            args.baseline = Path(tmp) / "reordered.npz"
            np.savez(args.baseline, inputs=digest(texts[::-1]))
            with self.assertRaises(ValueError):
                compare(args, rows, 10)
            self.assertFalse(args.output.exists())

    def test_paired(self):
        import numpy as np

        from router import paired

        counts = paired(
            np.array([0, 0, 1, 1]),
            np.array([0, 1, 1, 0]),
            np.array([0, 0, 0, 0]),
            ["A", "B"],
        )
        self.assertEqual(
            counts["total"],
            {"both_correct": 1, "gained": 1, "lost": 1, "both_wrong": 1},
        )
        self.assertEqual(counts["by_class"]["A"]["gained"], 1)
        self.assertEqual(counts["by_class"]["B"]["lost"], 1)

    def test_paired_rejects_mismatched_labels(self):
        import numpy as np

        from router import paired

        truth = np.array([0, 1])
        for bad in (
            np.array(["A", "B"]),
            np.array([0]),
            np.array([-1, 1]),
            np.array([0, 2]),
        ):
            with self.assertRaises(ValueError):
                paired(truth, truth, bad, ["A", "B"])
