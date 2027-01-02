import unittest
from evaluate import metrics, choices, validate


class EvaluationTests(unittest.TestCase):
    def test_metrics(self):
        m = metrics(["a", "a", "b"], ["a", "c", "a"], ["a", "b", "c"])
        self.assertEqual(m["correct"], 1)
        self.assertEqual(m["macro_f1"], .25)
        self.assertEqual(m["matrix"][0], [1, 0, 1])
        with self.assertRaises(ValueError):
            metrics(["a"], ["x"], ["a", "b"])

    def test_token_boundary(self):
        self.assertEqual(choices([1], [[1, 2], [1, 3]]), [2, 3])
        for bad in [[1, 2], [1, 3, 4], [4, 3], [1]]:
            with self.assertRaises(ValueError):
                choices([1], [[1, 2], bad])

    def test_split(self):
        row = dict(id="1", user="a", label="x")
        for rows in [[], [row, row], [row, dict(row, id="2")], [dict(row, label="z")]]:
            with self.assertRaises(ValueError):
                validate(rows, ["x", "y"])

    def test_provenance(self):
        from provenance import record, verify
        train = [dict(user=" X ", assistant="answer")]
        dev = [dict(messages=[dict(role="user", content="Y"), dict(role="assistant", content="a")])]
        with self.assertRaises(ValueError):
            record(train, train, "config")
        info = record(train, dev, "config")
        verify(info, [dict(user="z")], "config")
        for text, config in [("x", "config"), (" y", "config"), ("z", "changed")]:
            with self.assertRaises(ValueError):
                verify(info, [dict(user=text, system="other")], config)
        with self.assertRaises(ValueError):
            verify({}, [dict(user="z")], "config")
