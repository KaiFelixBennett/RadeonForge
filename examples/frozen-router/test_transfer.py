import unittest

import numpy as np

from transfer import experiment, linear


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.x = np.tile(np.eye(2), (8, 1))
        self.y = np.arange(16) % 2

    def test_bad_probabilities(self):
        for bad in (self.x * 2, self.x - 0.1, self.x[:-1]):
            with self.assertRaises(ValueError):
                linear(self.x, self.y, bad)

    def test_one_hot_matches_direct(self):
        a = linear(self.x, self.y)
        b = linear(self.x, self.y, self.x)
        np.testing.assert_allclose(
            a.predict_proba(self.x), b.predict_proba(self.x), atol=1e-6
        )

    def test_label_flip_dev(self):
        texts = [f"task {i} class{v}" for i, v in enumerate(self.y)]

        def run():
            return experiment(texts, self.x, [self.x], self.y, 12)

        a = run()
        self.y[12:] = 1 - self.y[12:]
        b = run()
        for mode, score in a.items():
            self.assertEqual(score["correct"], 4)
            self.assertEqual(b[mode]["correct"], 0)
