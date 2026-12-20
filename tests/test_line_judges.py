import unittest

from src.main.line_judges import GitLineJudge, line_judges


class TestLineJudges(unittest.TestCase):
    def test_builds_four_named_algorithm_judges(self):
        judges = line_judges()
        self.assertEqual(
            [judge.name for judge in judges],
            ["Myers-Line", "Minimal-Line", "Patience-Line", "Histogram-Line"],
        )

    def test_all_algorithms_map_identical_lines_one_based(self):
        for judge in line_judges():
            with self.subTest(judge=judge.name):
                self.assertEqual(judge.diff(["a", "b"], ["a", "b"]), ({1: 1, 2: 2}, [], []))

    def test_line_insertion_and_deletion_remain_unmatched(self):
        judge = GitLineJudge("myers")
        self.assertEqual(judge.diff(["a", "b"], ["a", "extra", "b"]), ({1: 1, 2: 3}, [], [2]))
        self.assertEqual(judge.diff(["a", "extra", "b"], ["a", "b"]), ({1: 1, 3: 2}, [2], []))

    def test_replacement_uses_conservative_similarity_pairing(self):
        judge = GitLineJudge("myers")
        mapping, unmatched_old, unmatched_new = judge.diff(
            ["int total = a + b;"],
            ["int result = a + b;"],
        )
        self.assertEqual(mapping, {1: 1})
        self.assertEqual(unmatched_old, [])
        self.assertEqual(unmatched_new, [])

    def test_weak_or_ambiguous_replacement_abstains(self):
        judge = GitLineJudge("myers")
        mapping, unmatched_old, unmatched_new = judge.diff(["alpha"], ["totally unrelated text"])
        self.assertEqual(mapping, {})
        self.assertEqual(unmatched_old, [1])
        self.assertEqual(unmatched_new, [1])

    def test_reordered_lines_are_not_recovered_by_line_judge_alone(self):
        mapping, unmatched_old, unmatched_new = GitLineJudge("myers").diff(
            ["alpha", "beta", "gamma"], ["gamma", "alpha", "beta"]
        )
        self.assertTrue(mapping)
        self.assertEqual(set(mapping) | set(unmatched_old), {1, 2, 3})
        self.assertEqual(set(mapping.values()) | set(unmatched_new), {1, 2, 3})
        self.assertEqual(len(mapping.values()), len(set(mapping.values())))

    def test_mapping_is_one_to_one_for_duplicates(self):
        mapping, unmatched_old, unmatched_new = GitLineJudge("histogram").diff(
            ["same", "same", "tail"], ["same", "tail"]
        )
        self.assertEqual(len(mapping), len(set(mapping.values())))
        self.assertEqual(len(mapping) + len(unmatched_old), 3)
        self.assertEqual(len(set(mapping.values())) + len(unmatched_new), 2)


if __name__ == "__main__":
    unittest.main()
