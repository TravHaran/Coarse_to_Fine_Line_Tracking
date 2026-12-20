import unittest
from unittest.mock import patch

from src.main.git_diff import (
    GitDiffError,
    git_diff,
    parse_unified_diff,
)


class TestUnifiedDiffParser(unittest.TestCase):
    def test_maps_unchanged_lines_around_replacement(self):
        patch_text = "--- old\n+++ new\n@@ -2,2 +2,2 @@\n-old\n-keep?\n+new\n+also new\n"
        parsed = parse_unified_diff(patch_text, 4, 4)
        self.assertEqual(parsed.mapping, {1: 1, 4: 4})
        self.assertEqual(parsed.regions[0].old_lines, (2, 3))
        self.assertEqual(parsed.regions[0].new_lines, (2, 3))

    def test_zero_length_hunks_represent_insertions_and_deletions(self):
        insertion = parse_unified_diff("@@ -1,0 +2 @@\n+x\n", 2, 3)
        self.assertEqual(insertion.mapping, {1: 1, 2: 3})
        self.assertEqual(insertion.regions[0].old_lines, ())
        self.assertEqual(insertion.regions[0].new_lines, (2,))

        deletion = parse_unified_diff("@@ -2 +1,0 @@\n-x\n", 3, 2)
        self.assertEqual(deletion.mapping, {1: 1, 3: 2})
        self.assertEqual(deletion.regions[0].old_lines, (2,))
        self.assertEqual(deletion.regions[0].new_lines, ())

    def test_empty_files_and_empty_diff(self):
        self.assertEqual(parse_unified_diff("", 0, 0).mapping, {})
        self.assertEqual(parse_unified_diff("", 2, 2).mapping, {1: 1, 2: 2})

    def test_no_trailing_newline_marker_does_not_change_coordinates(self):
        patch_text = (
            "@@ -1 +1 @@\n-old\n\\ No newline at end of file\n+new\n\\ No newline at end of file\n"
        )
        parsed = parse_unified_diff(patch_text, 1, 1)
        self.assertEqual(parsed.regions[0].old_lines, (1,))
        self.assertEqual(parsed.regions[0].new_lines, (1,))

    def test_inconsistent_hunk_ranges_fail(self):
        with self.assertRaises(GitDiffError):
            parse_unified_diff("@@ -1,0 +2,0 @@\n", 3, 3)


class TestGitDiffIntegration(unittest.TestCase):
    def test_git_algorithms_return_expected_insertions(self):
        for algorithm in ("myers", "minimal", "patience", "histogram"):
            with self.subTest(algorithm=algorithm):
                result = git_diff(["a", "b"], ["a", "inserted", "b"], algorithm)
                self.assertEqual(result.mapping, {1: 1, 2: 3})
                self.assertEqual(result.regions[0].old_lines, ())
                self.assertEqual(result.regions[0].new_lines, (2,))

    def test_no_index_return_code_one_is_normal(self):
        result = git_diff(["old"], ["new"])
        self.assertEqual(result.regions[0].old_lines, (1,))

    def test_unsupported_algorithm_is_rejected(self):
        with self.assertRaises(ValueError):
            git_diff([], [], "unknown")

    def test_other_git_exit_codes_raise_execution_error(self):
        class Completed:
            returncode = 2
            stdout = ""
            stderr = "failed"

        with (
            patch("src.main.git_diff.subprocess.run", return_value=Completed()),
            self.assertRaisesRegex(GitDiffError, "status 2"),
        ):
            git_diff(["a"], ["b"])


if __name__ == "__main__":
    unittest.main()
