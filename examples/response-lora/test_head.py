import unittest
from head import rows_from, weights, rank


class HeadTests(unittest.TestCase):
    def test_labels(self):
        rows = [dict(user="text", assistant='{"class":"a"}')]
        self.assertEqual(rows_from(rows, "class"), (["text"], ["a"]))
        self.assertEqual(rows_from([dict(user="text", label="b")], None), (["text"], ["b"]))
        for text in ["", " "]:
            with self.assertRaises(ValueError):
                rows_from([dict(user=text, label="a")], None)

    def test_weights(self):
        self.assertEqual(weights([1, 4], .5), [1, .5])
        with self.assertRaises(ValueError):
            weights([0, 4], 0)

    def test_selection(self):
        self.assertGreater(rank(dict(macro_f1=.6, correct=5, epoch=5)),
                           rank(dict(macro_f1=.5, correct=6, epoch=5)))
        self.assertGreater(rank(dict(macro_f1=.6, correct=5, epoch=5)),
                           rank(dict(macro_f1=.6, correct=5, epoch=10)))

    def test_artifact(self):
        from predict_head import verify
        meta = dict(config_sha256="cfg", head_sha256="head")
        verify(meta, "cfg", "head")
        for a, b in [("bad", "head"), ("cfg", "bad")]:
            with self.assertRaises(ValueError):
                verify(meta, a, b)
