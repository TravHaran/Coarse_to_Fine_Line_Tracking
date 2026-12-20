import unittest

from src.main.baseline_diff import BaselineDiffEngine
from src.main.diff_engine import validate_result
from src.main.normalize import normalize_line


class TestBaselineDiffEngine(unittest.TestCase):
    def setUp(self):
        self.engine = BaselineDiffEngine()

    def test_identical_files(self):
        self.assertEqual(self.engine.diff(["a", "b"], ["a", "b"]), ({1: 1, 2: 2}, [], []))

    def test_empty_files(self):
        self.assertEqual(self.engine.diff([], []), ({}, [], []))

    def test_line_insertion(self):
        mapping, unmatched_old, unmatched_new = self.engine.diff(["a", "b"], ["a", "x", "b"])
        self.assertEqual(mapping, {1: 1, 2: 3})
        self.assertEqual(unmatched_old, [])
        self.assertEqual(unmatched_new, [2])

    def test_line_deletion(self):
        mapping, unmatched_old, unmatched_new = self.engine.diff(["a", "x", "b"], ["a", "b"])
        self.assertEqual(mapping, {1: 1, 3: 2})
        self.assertEqual(unmatched_old, [2])
        self.assertEqual(unmatched_new, [])

    def test_line_modification_is_unresolved(self):
        mapping, unmatched_old, unmatched_new = self.engine.diff(
            ["before", "old", "after"], ["before", "new", "after"]
        )
        self.assertEqual(mapping, {1: 1, 3: 3})
        self.assertEqual(unmatched_old, [2])
        self.assertEqual(unmatched_new, [2])

    def test_line_reordering_is_not_guessed_as_a_move(self):
        mapping, unmatched_old, unmatched_new = self.engine.diff(["a", "b"], ["b", "a"])
        self.assertEqual(len(mapping), 1)
        self.assertEqual(len(set(mapping.values())), len(mapping))
        self.assertEqual(sorted(unmatched_old + list(mapping)), [1, 2])
        self.assertEqual(sorted(unmatched_new + list(mapping.values())), [1, 2])

    def test_duplicate_lines_use_each_line_at_most_once(self):
        mapping, unmatched_old, unmatched_new = self.engine.diff(["x", "x", "x"], ["x", "x"])
        self.assertEqual(len(mapping), 2)
        self.assertEqual(len(set(mapping.values())), len(mapping))
        self.assertEqual(len(unmatched_old), 1)
        self.assertEqual(unmatched_new, [])

    def test_repeated_blocks(self):
        old = ["start", "a", "b", "end", "start", "a", "b", "end"]
        new = ["start", "a", "b", "end"]
        mapping, unmatched_old, unmatched_new = self.engine.diff(old, new)
        self.assertEqual(mapping, {1: 1, 2: 2, 3: 3, 4: 4})
        self.assertEqual(unmatched_old, [5, 6, 7, 8])
        self.assertEqual(unmatched_new, [])

    def test_whitespace_normalization_before_diff(self):
        old = [normalize_line("  INT   x = 1; ")]
        new = [normalize_line("int x = 1;")]
        self.assertEqual(self.engine.diff(old, new), ({1: 1}, [], []))

    def test_one_based_indexing(self):
        mapping, unmatched_old, unmatched_new = self.engine.diff(
            ["removed", "keep"], ["keep", "added"]
        )
        self.assertEqual(mapping, {2: 1})
        self.assertEqual(unmatched_old, [1])
        self.assertEqual(unmatched_new, [2])

    def test_result_validation_rejects_duplicate_targets(self):
        with self.assertRaises(ValueError):
            validate_result(({1: 1, 2: 1}, [], []), 2, 1)


if __name__ == "__main__":
    unittest.main()
