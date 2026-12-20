import unittest

from src.main.normalize import normalize_line


class TestNormalization(unittest.TestCase):
    def test_lowercase(self):
        self.assertEqual(normalize_line("System.out.println()"), "system.out.println()")

    def test_whitespace(self):
        self.assertEqual(normalize_line("int    x   =   10;"), "int x = 10;")

    def test_leading_trailing_whitespace(self):
        self.assertEqual(normalize_line("   int x = 10;   "), "int x = 10;")

    def test_empty_line(self):
        self.assertEqual(normalize_line("   "), "")


if __name__ == "__main__":
    unittest.main()
