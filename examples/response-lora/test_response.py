import unittest
from response import split_example


class ResponseTests(unittest.TestCase):
    def test_first_answer_and_end_token(self):
        self.assertEqual(split_example([1, 2], [1, 2, 3, 4], 4), ([1, 2, 3], [3, 4]))

    def test_no_silent_truncation_or_prompt_training(self):
        for prompt, full in [([], [1]), ([1], [1]), ([1], [2, 3]), ([1], [1, 2, 3])]:
            with self.assertRaises(ValueError):
                split_example(prompt, full, 2)


class ValidationTests(unittest.TestCase):
    def test_overlap_and_empty(self):
        from response import check_split
        sample = ([1, 2], [3])
        for dev in [[], [sample], [([1, 2], [4])]]:
            with self.assertRaises(ValueError):
                check_split([sample], dev)
        check_split([sample], [([1, 4], [3])])
