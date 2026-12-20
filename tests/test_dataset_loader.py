import tempfile
import unittest
from pathlib import Path

from src.main.dataset_loader import load_dataset

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class TestDatasetLoader(unittest.TestCase):
    def test_loads_repository_annotations_and_resolves_paths(self):
        pairs = load_dataset(REPOSITORY_ROOT / "dataset" / "mappings")
        self.assertTrue(pairs)
        for pair in pairs:
            self.assertTrue(pair.old_file.is_file())
            self.assertTrue(pair.new_file.is_file())
            self.assertTrue(pair.ground_truth)
            self.assertTrue(all(old != -1 or new != -1 for old, new in pair.ground_truth))

    def test_accepts_minus_one_mapping_sentinels(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            mappings = root / "maps"
            old_dir = root / "original"
            new_dir = root / "modified"
            mappings.mkdir()
            old_dir.mkdir()
            new_dir.mkdir()
            (old_dir / "old.txt").write_text("one\ntwo\n", encoding="utf-8")
            (new_dir / "new.txt").write_text("one\nthree\n", encoding="utf-8")
            (mappings / "pair.xml").write_text(
                '<lineMapping oldFile="../original/old.txt" newFile="../modified/new.txt">'
                '<mapping oldLine="1" newLine="1" />'
                '<mapping oldLine="2" newLine="-1" />'
                '<mapping oldLine="-1" newLine="2" />'
                "</lineMapping>",
                encoding="utf-8",
            )
            pair = load_dataset(mappings)[0]
            self.assertEqual(pair.ground_truth, ((1, 1), (2, -1), (-1, 2)))

    def test_rejects_out_of_bounds_line(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "old.txt").write_text("old\n", encoding="utf-8")
            (root / "new.txt").write_text("new\n", encoding="utf-8")
            (root / "bad.xml").write_text(
                '<lineMapping oldFile="old.txt" newFile="new.txt">'
                '<mapping oldLine="2" newLine="1" /></lineMapping>',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "out of bounds"):
                load_dataset(root)

    def test_rejects_duplicate_source_annotation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "old.txt").write_text("one\n", encoding="utf-8")
            (root / "new.txt").write_text("one\ntwo\n", encoding="utf-8")
            (root / "duplicate.xml").write_text(
                '<lineMapping oldFile="old.txt" newFile="new.txt">'
                '<mapping oldLine="1" newLine="1" />'
                '<mapping oldLine="1" newLine="2" /></lineMapping>',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "annotated more than once"):
                load_dataset(root)

    def test_rejects_malformed_annotation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "old.txt").write_text("one\n", encoding="utf-8")
            (root / "new.txt").write_text("one\n", encoding="utf-8")
            (root / "malformed.xml").write_text(
                '<lineMapping oldFile="old.txt" newFile="new.txt">'
                '<mapping oldLine="nope" newLine="1" /></lineMapping>',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Invalid line number"):
                load_dataset(root)


if __name__ == "__main__":
    unittest.main()
