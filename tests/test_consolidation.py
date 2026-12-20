"""Contract tests for the only supported many-to-one mapping."""

import unittest

from src.main.diff_engine import validate_result


class ConsolidationTests(unittest.TestCase):
    def setUp(self):
        self.old = ["calculate(", "price,", "tax);"]
        self.new = ["calculate(price, tax);"]
        self.result = ({1: 1, 2: 1, 3: 1}, [], [])

    def test_exact_join_requires_opt_in(self):
        with self.assertRaisesRegex(ValueError, "at most once"):
            validate_result(self.result, 3, 1)
        validate_result(
            self.result, 3, 1, allow_consolidation=True, old_lines=self.old, new_lines=self.new
        )

    def test_consolidations_need_source_text(self):
        with self.assertRaisesRegex(ValueError, "Source lines"):
            validate_result(self.result, 3, 1, allow_consolidation=True)

    def test_invalid_joins(self):
        cases = [
            (["foo(", "x++;", "a);"], ["foo(a);"], ({1: 1, 3: 1}, [2], []), "Non-contiguous"),
            (["x++;", "y++;"], ["x++;"], ({1: 1, 2: 1}, [], []), "Invalid consolidation"),
            (["foo(", "", "a);"], ["foo(a);"], self.result, "Empty line"),
        ]
        for old, new, result, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                validate_result(
                    result,
                    len(old),
                    len(new),
                    allow_consolidation=True,
                    old_lines=old,
                    new_lines=new,
                )

    def test_duplicate_unmatched_lines_are_invalid(self):
        for result in [({}, [1, 1], [1]), ({}, [1], [1, 1])]:
            with self.subTest(result=result), self.assertRaisesRegex(ValueError, "at most once"):
                validate_result(result, 1, 1, allow_consolidation=True)

    def test_line_coverage_and_bounds(self):
        validate_result(({}, [], []), 0, 0)
        validate_result(({1: 1}, [2], []), 2, 1)
        for result in [({1: 2}, [2], [1]), ({1: 1}, [], []), ({1: 1}, [1, 2], [])]:
            with self.subTest(result=result), self.assertRaises(ValueError):
                validate_result(result, 2, 1)
