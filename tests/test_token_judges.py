import unittest

from src.main.token_judges import GitTokenJudge, token_judges, tokenize_line, tokenize_lines


class TestTokenizer(unittest.TestCase):
    def test_preserves_identifiers_numbers_punctuation_and_operators(self):
        self.assertEqual(
            tokenize_line("int sum = a + b;"),
            ["int", "sum", "=", "a", "+", "b", ";"],
        )
        self.assertEqual(
            tokenize_line("result >>= value + 1.5;"),
            ["result", ">>=", "value", "+", "1.5", ";"],
        )

    def test_tokens_keep_one_based_source_line_numbers(self):
        self.assertEqual(
            tokenize_lines(["x = 1;", "", "return x;"]),
            [("x", 1), ("=", 1), ("1", 1), (";", 1), ("return", 3), ("x", 3), (";", 3)],
        )


class TestTokenJudges(unittest.TestCase):
    def test_builds_four_named_token_judges(self):
        self.assertEqual(
            [judge.name for judge in token_judges()],
            ["Myers-Token", "Minimal-Token", "Patience-Token", "Histogram-Token"],
        )

    def test_projects_matched_tokens_from_modified_line(self):
        old = ["int sum = a + b;"]
        new = ["int total = a + b;"]
        mapping, unmatched_old, unmatched_new = GitTokenJudge("myers").diff(old, new)
        self.assertEqual(mapping, {1: 1})
        self.assertEqual(unmatched_old, [])
        self.assertEqual(unmatched_new, [])

    def test_token_votes_can_match_with_line_insertions(self):
        judge = GitTokenJudge("patience")
        mapping, unmatched_old, unmatched_new = judge.diff(
            ["int total = a + b;", "return total;"],
            ["// new comment", "int result = a + b;", "return result;"],
        )
        self.assertEqual(mapping, {1: 2, 2: 3})
        self.assertEqual(unmatched_old, [])
        self.assertEqual(unmatched_new, [1])

    def test_weak_token_overlap_abstains(self):
        mapping, unmatched_old, unmatched_new = GitTokenJudge("myers").diff(
            ["alpha = 2;"],
            ["return omega;"],
        )
        self.assertEqual(mapping, {})
        self.assertEqual(unmatched_old, [1])
        self.assertEqual(unmatched_new, [1])

    def test_mapping_is_one_to_one(self):
        mapping, unmatched_old, unmatched_new = GitTokenJudge("histogram").diff(
            ["int x = 1;", "int x = 1;"],
            ["int x = 1;"],
        )
        self.assertEqual(len(mapping), len(set(mapping.values())))
        self.assertEqual(len(mapping) + len(unmatched_old), 2)
        self.assertEqual(len(set(mapping.values())) + len(unmatched_new), 1)

    def test_empty_or_tokenless_lines_are_unresolved(self):
        mapping, unmatched_old, unmatched_new = GitTokenJudge("myers").diff(["", "   "], [""])
        self.assertEqual(mapping, {})
        self.assertEqual(unmatched_old, [1, 2])
        self.assertEqual(unmatched_new, [1])


if __name__ == "__main__":
    unittest.main()
