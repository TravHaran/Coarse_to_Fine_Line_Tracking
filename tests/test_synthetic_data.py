import tempfile
import unittest
from pathlib import Path

from src.main.synthetic_data import (
    MutationConfig,
    SourceLine,
    collect_source_files,
    generate_pairs,
    mutate_source,
    read_source_file,
    save_generation_config,
    split_corpus_files,
)


class TestSyntheticMutationGenerator(unittest.TestCase):
    def setUp(self):
        self.source = [
            SourceLine(index, content)
            for index, content in enumerate(
                [
                    "def calculate(total, value):",
                    "    result = total + value",
                    "    return result",
                    "",
                ],
                start=1,
            )
        ]

    def test_original_ids_are_preserved_and_deletions_map_to_minus_one(self):
        config = MutationConfig(
            mutation_rate=1.0,
            min_mutations=1,
            max_mutations=1,
            mutation_rates={"delete_line": 1.0},
        )
        pair = mutate_source("fixture", self.source, seed=3, config=config)
        self.assertEqual([line.original_id for line in pair.old_lines], [1, 2, 3, 4])
        self.assertEqual(len([line for line in pair.new_lines if line.original_id is not None]), 3)
        self.assertEqual(sorted(pair.ground_truth), [1, 2, 3, 4])
        self.assertEqual(list(pair.ground_truth.values()).count(-1), 1)

    def test_inserted_and_copied_lines_have_no_original_id(self):
        for operation in ("insert_line", "duplicate_line", "duplicate_block"):
            with self.subTest(operation=operation):
                config = MutationConfig(
                    mutation_rate=1.0,
                    min_mutations=1,
                    max_mutations=1,
                    mutation_rates={operation: 1.0},
                )
                pair = mutate_source("fixture", self.source, seed=9, config=config)
                self.assertTrue(any(line.original_id is None for line in pair.new_lines))
                original_ids = [line.original_id for line in pair.old_lines]
                self.assertEqual(len(original_ids), len(set(original_ids)))

    def test_content_edits_keep_their_source_identity(self):
        for operation in (
            "modify_line",
            "rename_identifier",
            "modify_expression",
            "modify_whitespace",
        ):
            with self.subTest(operation=operation):
                config = MutationConfig(
                    mutation_rate=1.0,
                    min_mutations=1,
                    max_mutations=1,
                    mutation_rates={operation: 1.0},
                )
                pair = mutate_source("fixture", self.source, seed=11, config=config)
                self.assertEqual(
                    {line.original_id for line in pair.old_lines},
                    {line.original_id for line in pair.new_lines if line.original_id is not None},
                )
                self.assertIn(operation, pair.mutation_categories)

    def test_moves_preserve_ids_and_block_operations_are_supported(self):
        for operation in ("move_line", "move_block"):
            with self.subTest(operation=operation):
                config = MutationConfig(
                    mutation_rate=1.0,
                    min_mutations=1,
                    max_mutations=1,
                    mutation_rates={operation: 1.0},
                )
                pair = mutate_source("fixture", self.source, seed=20, config=config)
                self.assertCountEqual(
                    [line.original_id for line in pair.old_lines],
                    [line.original_id for line in pair.new_lines],
                )
                self.assertIn(operation, pair.mutation_categories)

    def test_mapping_comes_from_preserved_ids_and_is_one_based(self):
        pair = mutate_source("fixture", self.source, seed=42)
        reverse = {
            line.original_id: index
            for index, line in enumerate(pair.new_lines, start=1)
            if line.original_id is not None
        }
        for old_position, old_line in enumerate(pair.old_lines, start=1):
            self.assertEqual(pair.ground_truth[old_position], reverse.get(old_line.original_id, -1))

    def test_mutation_seed_is_reproducible(self):
        config = MutationConfig()
        first = mutate_source("fixture", self.source, seed=123, config=config)
        second = mutate_source("fixture", self.source, seed=123, config=config)
        self.assertEqual(first.ground_truth, second.ground_truth)
        self.assertEqual(first.old_content(), second.old_content())
        self.assertEqual(first.new_content(), second.new_content())
        self.assertEqual(first.events, second.events)

    def test_corpus_split_happens_by_source_file_and_is_seeded(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            files = []
            for name in ("a.py", "b.py", "c.py", "d.py", "e.py", "f.py"):
                path = Path(temporary_directory) / name
                path.write_text("x = 1\n", encoding="utf-8")
                files.append(path)
            first = split_corpus_files(files, seed=90)
            second = split_corpus_files(files, seed=90)
            self.assertEqual(first, second)
            groups = [{path for path in values} for values in first.values()]
            self.assertFalse(groups[0] & groups[1])
            self.assertFalse(groups[0] & groups[2])
            self.assertFalse(groups[1] & groups[2])
            self.assertEqual(set.union(*groups), {path.resolve() for path in files})

    def test_corpus_collector_is_configurable_and_excludes_eval_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "example.java").write_text("class A {}\n", encoding="utf-8")
            (root / "test_example.java").write_text("class Test {}\n", encoding="utf-8")
            paths = collect_source_files([root], extensions=(".java",), max_files=10)
            self.assertEqual(paths, [(root / "example.java").resolve()])

    def test_explicit_corpus_exclusions_keep_external_eval_data_out(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            training = root / "training"
            evaluation = root / "instructor-evaluation"
            training.mkdir()
            evaluation.mkdir()
            (training / "sample.py").write_text("x = 1\n", encoding="utf-8")
            (evaluation / "answer.py").write_text("x = 2\n", encoding="utf-8")
            paths = collect_source_files(
                [root],
                extensions=(".py",),
                exclude_roots=(evaluation,),
            )
            self.assertEqual(paths, [(training / "sample.py").resolve()])

    def test_generation_config_persists_seed_and_file_split(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            paths = []
            for name in ("a.py", "b.py", "c.py"):
                path = root / name
                path.write_text("x = 1\n", encoding="utf-8")
                paths.append(path)
            splits = split_corpus_files(paths, seed=2)
            output = root / "config" / "generation.json"
            save_generation_config(output, paths, splits, 2, MutationConfig(), 2, 10)
            content = output.read_text(encoding="utf-8")
            self.assertIn('"seed": 2', content)
            self.assertIn('"training_prohibited_roots"', content)

    def test_generate_pairs_never_reuses_source_across_splits(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            paths = []
            for name in ("a.py", "b.py", "c.py"):
                path = root / name
                path.write_text("x = 1\ny = x + 1\n", encoding="utf-8")
                paths.append(path)
            split = split_corpus_files(paths, seed=45)
            pairs = generate_pairs(split, examples_per_file=2, seed=45, max_lines=10)
            source_sets = {
                name: {pair.source_id for pair in values} for name, values in pairs.items()
            }
            self.assertFalse(source_sets["train"] & source_sets["validation"])
            self.assertFalse(source_sets["train"] & source_sets["test"])
            self.assertFalse(source_sets["validation"] & source_sets["test"])
            self.assertEqual(len(pairs["train"]), 2 * len(split["train"]))

    def test_explicit_evaluation_files_are_excluded(self):
        files = ["dataset/original/counter_v1.java", "eval_dataset/eclipseTest/GC2_1.java"]
        self.assertEqual(collect_source_files(files, extensions=[".java"]), [])

    def test_read_source_file_bounds_line_count(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "source.py"
            path.write_text("a\nb\nc\n", encoding="utf-8")
            lines = read_source_file(path, max_lines=2)
            self.assertEqual([line.original_id for line in lines], [1, 2])


if __name__ == "__main__":
    unittest.main()
