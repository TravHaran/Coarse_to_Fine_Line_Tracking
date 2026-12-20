import contextlib
import io
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from src.main.github_demo import (
    GitHubDemoError,
    compare_lines,
    fetch_github_file,
    format_mapping,
    github_raw_url,
    main,
)


class TestGitHubUrlHandling(unittest.TestCase):
    def test_blob_link_converts_to_raw_file_url(self):
        self.assertEqual(
            github_raw_url("https://github.com/acme/demo/blob/main/src/app.py#L10"),
            "https://raw.githubusercontent.com/acme/demo/main/src/app.py",
        )

    def test_raw_link_is_supported(self):
        self.assertEqual(
            github_raw_url("https://raw.githubusercontent.com/acme/demo/abc123/app.py"),
            "https://raw.githubusercontent.com/acme/demo/abc123/app.py",
        )

    def test_rejects_non_github_or_non_https_urls(self):
        for url in (
            "http://github.com/acme/demo/blob/main/app.py",
            "https://example.com/acme/demo/blob/main/app.py",
            "https://github.com.evil.example/acme/demo/blob/main/app.py",
            "https://user@github.com/acme/demo/blob/main/app.py",
        ):
            with self.subTest(url=url), self.assertRaises(GitHubDemoError):
                github_raw_url(url)

    def test_rejects_folders_encoded_traversal_and_slash_revision(self):
        for url in (
            "https://github.com/acme/demo/tree/main/src",
            "https://github.com/acme/demo/blob/main/%2e%2e/app.py",
            "https://github.com/acme/demo/blob/feature%2Fbranch/src/app.py",
            "https://github.com/acme/demo/blob/main/src%2Fapp.py",
        ):
            with self.subTest(url=url), self.assertRaises(GitHubDemoError):
                github_raw_url(url)


class TestGitHubFetch(unittest.TestCase):
    def test_fetch_reads_utf8_text_and_splits_lines(self):
        response = MagicMock()
        response.read.return_value = b"\xef\xbb\xbffirst\r\nsecond\n"
        opener = MagicMock()
        opener.open.return_value.__enter__.return_value = response
        with patch("src.main.github_demo.build_opener", return_value=opener):
            self.assertEqual(
                fetch_github_file("https://github.com/acme/demo/blob/main/code.py"),
                ["first", "second"],
            )
        response.read.assert_called_once_with(120_001)

    def test_binary_non_utf8_oversized_and_too_many_lines_are_rejected(self):
        values = (
            (b"\x00", {}),
            (b"\xff", {}),
            (b"large", {"max_bytes": 2}),
            (b"a\nb\nc", {"max_lines": 2}),
            (b"12345", {"max_line_chars": 4}),
        )
        for content, limits in values:
            response = MagicMock()
            response.read.return_value = content
            opener = MagicMock()
            opener.open.return_value.__enter__.return_value = response
            with (
                self.subTest(limits=limits),
                patch("src.main.github_demo.build_opener", return_value=opener),
                self.assertRaises(GitHubDemoError),
            ):
                fetch_github_file("https://github.com/acme/demo/blob/main/code.py", **limits)

    def test_http_and_redirect_failures_are_reported(self):
        opener = MagicMock()
        opener.open.side_effect = HTTPError("url", 404, "Not Found", {}, None)
        with (
            patch("src.main.github_demo.build_opener", return_value=opener),
            self.assertRaisesRegex(GitHubDemoError, "HTTP 404"),
        ):
            fetch_github_file("https://github.com/acme/demo/blob/main/missing.py")
        opener.open.side_effect = HTTPError("url", 302, "Found", {}, None)
        with (
            patch("src.main.github_demo.build_opener", return_value=opener),
            self.assertRaisesRegex(GitHubDemoError, "redirected"),
        ):
            fetch_github_file("https://github.com/acme/demo/blob/main/code.py")


class TestLineMappingDemo(unittest.TestCase):
    def test_majority_strategy_uses_existing_engine_and_outputs_one_based_mapping(self):
        old = ["alpha();", "beta();", "gamma();"]
        new = ["gamma();", "alpha();", "beta();"]
        mapping = compare_lines(old, new, strategy="majority")
        rendered = format_mapping(old, mapping)
        self.assertIn("Old file line    New file line", rendered)
        self.assertEqual(len(mapping), 3)
        self.assertEqual(
            len({value for value in mapping.values() if value > 0}),
            len([value for value in mapping.values() if value > 0]),
        )
        self.assertTrue(
            all(
                old_line >= 1 and (new_line == -1 or new_line >= 1)
                for old_line, new_line in mapping.items()
            )
        )

    def test_ml_strategy_uses_the_persisted_reliability_model(self):
        old = ["public int add(int a, int b) {", "return a + b;", "}"]
        new = ["public int multiply(int a, int b) {", "return a * b;", "}"]
        mapping = compare_lines(old, new, strategy="ml")
        self.assertEqual(set(mapping), {1, 2, 3})
        self.assertTrue(all(value == -1 or value > 0 for value in mapping.values()))

    def test_cli_prints_mapping_and_handles_fetch_errors(self):
        output = io.StringIO()
        with (
            patch("src.main.github_demo.fetch_github_file", side_effect=[["old"], ["new"]]),
            patch("src.main.github_demo.compare_lines", return_value={1: -1}),
            contextlib.redirect_stdout(output),
        ):
            status = main(
                [
                    "https://github.com/acme/demo/blob/main/old.py",
                    "https://github.com/acme/demo/blob/main/new.py",
                    "--strategy",
                    "majority",
                ]
            )
        self.assertEqual(status, 0)
        self.assertIn("1                -1", output.getvalue())
        self.assertIn("Compared 1 original lines; accepted 0 mappings", output.getvalue())

        errors = io.StringIO()
        with (
            patch(
                "src.main.github_demo.fetch_github_file", side_effect=GitHubDemoError("bad link")
            ),
            contextlib.redirect_stderr(errors),
        ):
            status = main(
                [
                    "https://github.com/acme/demo/blob/main/old.py",
                    "https://github.com/acme/demo/blob/main/new.py",
                ]
            )
        self.assertEqual(status, 2)
        self.assertIn("bad link", errors.getvalue())

    def test_unknown_strategy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Strategy must"):
            compare_lines(["a"], ["a"], strategy="active")


if __name__ == "__main__":
    unittest.main()
