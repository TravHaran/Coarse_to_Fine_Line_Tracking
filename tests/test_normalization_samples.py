"""Check normalization on the Java examples without printing during test discovery."""

import unittest
from pathlib import Path

from src.main.normalize import normalize_file, normalize_line


class NormalizationSampleTests(unittest.TestCase):
    def test_preserve_line_numbers_in_samples(self):
        folder = Path(__file__).parent / "normalization_samples"
        files = sorted(folder.glob("*.java"))
        self.assertTrue(files)
        for path in files:
            with self.subTest(file=path.name):
                lines = path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(
                    normalize_file(str(path)), [normalize_line(line) for line in lines]
                )
