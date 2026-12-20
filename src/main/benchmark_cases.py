"""Load manual and held-out synthetic comparisons for adaptive evaluation."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .dataset_loader import DatasetPair
from .normalize import normalize_file, normalize_line
from .synthetic_data import MutationConfig, SyntheticPair, generate_pairs


@dataclass(frozen=True)
class BenchmarkCase:
    """One comparison with labels kept separate from algorithm inputs."""

    name: str
    split: str
    old_lines: tuple[str, ...]
    new_lines: tuple[str, ...]
    ground_truth: Mapping[int, int]
    categories_by_old_line: Mapping[int, tuple[str, ...]] = field(default_factory=dict)


def cases_from_synthetic(pairs: Sequence[SyntheticPair], split: str) -> list[BenchmarkCase]:
    """Convert ID-tracked test pairs to normalized evaluation cases."""
    cases = []
    category_by_id: dict[str, set[str]] = {
        "move_line": {"moved"},
        "move_block": {"moved"},
        "modify_line": {"modified"},
        "rename_identifier": {"modified"},
        "modify_expression": {"modified"},
        "modify_whitespace": {"modified"},
        "duplicate_line": {"duplicated"},
        "duplicate_block": {"duplicated"},
        "delete_line": {"deleted"},
    }
    for index, pair in enumerate(pairs, start=1):
        categories: dict[int, set[str]] = {}
        for event in pair.events:
            for original_id in event.original_ids:
                categories.setdefault(original_id, set()).update(
                    category_by_id.get(event.category, set())
                )
        per_line = {}
        for old_line, source in enumerate(pair.old_lines, start=1):
            labels = (
                categories.get(source.original_id, set())
                if source.original_id is not None
                else set()
            )
            if not labels:
                labels = {"unchanged"}
            per_line[old_line] = tuple(sorted(labels))
        cases.append(
            BenchmarkCase(
                f"synthetic-{index}:{Path(pair.source_id).name}",
                split,
                tuple(normalize_line(line) for line in pair.old_content()),
                tuple(normalize_line(line) for line in pair.new_content()),
                dict(pair.ground_truth),
                per_line,
            )
        )
    return cases


def cases_from_dataset(pairs: Sequence[DatasetPair], split: str) -> list[BenchmarkCase]:
    """Convert XML-mapped files without exposing their labels to judges."""
    return [
        BenchmarkCase(
            pair.name,
            split,
            tuple(normalize_file(str(pair.old_file))),
            tuple(normalize_file(str(pair.new_file))),
            {old: new for old, new in pair.ground_truth if old > 0},
            {},
        )
        for pair in pairs
    ]


def load_heldout_synthetic_cases(config_path: str | Path) -> list[BenchmarkCase]:
    """Regenerate only reserved test-file mutations from a training manifest."""
    config_file = Path(config_path).expanduser().resolve()
    if not config_file.is_file():
        raise FileNotFoundError(f"Synthetic generation manifest not found: {config_file}")
    payload = json.loads(config_file.read_text(encoding="utf-8"))
    split_files = payload.get("splits", {})
    train_files = set(split_files.get("train", []))
    validation_files = set(split_files.get("validation", []))
    test_files = set(split_files.get("test", []))
    if not test_files:
        raise ValueError("Synthetic manifest has no held-out test source files")
    if (
        (train_files & test_files)
        or (validation_files & test_files)
        or (train_files & validation_files)
    ):
        raise ValueError("Synthetic source-file splits overlap; refusing to evaluate leaky data")
    missing = [path for path in test_files if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(
            "Held-out corpus files are unavailable; rerun training with a local corpus and preserve its manifest"
        )
    mutation = payload["mutation_config"]
    mutation_config = MutationConfig(
        mutation_rate=mutation["mutation_rate"],
        min_mutations=mutation["min_mutations"],
        max_mutations=mutation["max_mutations"],
        mutation_rates=mutation["mutation_rates"],
    )
    generated = generate_pairs(
        {"test": [Path(path) for path in sorted(test_files)]},
        examples_per_file=payload["examples_per_file"],
        seed=payload["seed"],
        config=mutation_config,
        max_lines=payload["max_lines"],
    )
    return cases_from_synthetic(generated["test"], "Held-out synthetic test")
