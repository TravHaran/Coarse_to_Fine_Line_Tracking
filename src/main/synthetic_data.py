"""Reproducible, source-file-separated synthetic training pair generation.

Training examples are produced from a configurable source corpus and never
read labels or code from the hand-annotated evaluation datasets.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .corpus import collect_source_files, split_corpus_files

__all__ = [
    "MutationConfig",
    "MutationEvent",
    "SourceLine",
    "SyntheticPair",
    "collect_source_files",
    "generate_pairs",
    "mutate_source",
    "read_source_file",
    "save_generation_config",
    "split_corpus_files",
]


@dataclass
class SourceLine:
    """One line in a synthetic file; original IDs track lineage through edits."""

    original_id: int | None
    content: str


@dataclass(frozen=True)
class MutationConfig:
    """Rates and generation limits for synthetic mutations."""

    mutation_rate: float = 0.75
    min_mutations: int = 1
    max_mutations: int = 5
    mutation_rates: Mapping[str, float] = field(
        default_factory=lambda: {
            "insert_line": 1.0,
            "delete_line": 0.8,
            "modify_line": 1.0,
            "move_line": 0.6,
            "move_block": 0.5,
            "duplicate_line": 0.7,
            "duplicate_block": 0.4,
            "rename_identifier": 0.8,
            "modify_expression": 0.8,
            "modify_whitespace": 0.6,
        }
    )

    def __post_init__(self) -> None:
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must be between zero and one")
        if self.min_mutations < 1 or self.max_mutations < self.min_mutations:
            raise ValueError("mutation limits must satisfy 1 <= min_mutations <= max_mutations")
        if any(weight < 0 for weight in self.mutation_rates.values()):
            raise ValueError("mutation weights cannot be negative")
        if not any(self.mutation_rates.values()):
            raise ValueError("at least one mutation must have positive weight")


@dataclass(frozen=True)
class MutationEvent:
    """Mutation category and source IDs affected by one operation."""

    category: str
    original_ids: tuple[int, ...]


@dataclass(frozen=True)
class SyntheticPair:
    """An original/mutated pair and its ID-derived ground truth."""

    source_id: str
    old_lines: tuple[SourceLine, ...]
    new_lines: tuple[SourceLine, ...]
    ground_truth: dict[int, int]
    events: tuple[MutationEvent, ...]

    @property
    def mutation_categories(self) -> tuple[str, ...]:
        return tuple(sorted({event.category for event in self.events}))

    def old_content(self) -> list[str]:
        return [line.content for line in self.old_lines]

    def new_content(self) -> list[str]:
        return [line.content for line in self.new_lines]


def read_source_file(path: str | Path, max_lines: int = 100) -> list[SourceLine]:
    """Read a bounded source snippet and assign stable within-file IDs."""
    if max_lines < 1:
        raise ValueError("max_lines must be positive")
    source = Path(path)
    lines = source.read_text(encoding="utf-8", errors="replace").splitlines()
    selected = lines[:max_lines]
    return [SourceLine(index, content) for index, content in enumerate(selected, start=1)]


def mutate_source(
    source_id: str,
    original_lines: Sequence[SourceLine],
    seed: int,
    config: MutationConfig | None = None,
) -> SyntheticPair:
    """Apply individual/combined mutations while preserving lineage IDs."""
    config = config or MutationConfig()
    rng = random.Random(seed)
    old_lines = [
        SourceLine(index, line.content) for index, line in enumerate(original_lines, start=1)
    ]
    current = [SourceLine(line.original_id, line.content) for line in old_lines]
    if not current:
        current = [SourceLine(None, "")]
    operation_names = [name for name, weight in config.mutation_rates.items() if weight > 0]
    weights = [config.mutation_rates[name] for name in operation_names]
    mutation_count = rng.randint(config.min_mutations, config.max_mutations)
    events: list[MutationEvent] = []

    for _ in range(mutation_count):
        operation = rng.choices(operation_names, weights=weights, k=1)[0]
        if rng.random() > config.mutation_rate and events:
            continue
        event = _apply_mutation(current, operation, rng)
        if event is not None:
            events.append(event)

    if not events:
        available = [name for name in operation_names if name != "delete_line"] or operation_names
        event = _apply_mutation(current, rng.choice(available), rng)
        if event is not None:
            events.append(event)

    old_positions = {line.original_id: index for index, line in enumerate(old_lines, start=1)}
    new_positions = {
        line.original_id: index
        for index, line in enumerate(current, start=1)
        if line.original_id is not None
    }
    ground_truth = {
        old_position: new_positions.get(original_id, -1)
        for original_id, old_position in old_positions.items()
    }
    return SyntheticPair(
        source_id,
        tuple(old_lines),
        tuple(current),
        ground_truth,
        tuple(events),
    )


def generate_pairs(
    split_files: Mapping[str, Sequence[str | Path]],
    examples_per_file: int = 2,
    seed: int = 42,
    config: MutationConfig | None = None,
    max_lines: int = 100,
) -> dict[str, list[SyntheticPair]]:
    """Generate synthetic pairs only after source files are split by group."""
    if examples_per_file < 1:
        raise ValueError("examples_per_file must be positive")
    config = config or MutationConfig()
    output: dict[str, list[SyntheticPair]] = {split: [] for split in split_files}
    for split_name, paths in split_files.items():
        for path in paths:
            source_path = Path(path).expanduser().resolve()
            original = read_source_file(source_path, max_lines)
            for version in range(examples_per_file):
                pair_seed = _stable_seed(seed, split_name, str(source_path), version)
                output[split_name].append(
                    mutate_source(str(source_path), original, pair_seed, config)
                )
    return output


def save_generation_config(
    output_path: str | Path,
    source_files: Sequence[str | Path],
    split_files: Mapping[str, Sequence[str | Path]],
    seed: int,
    config: MutationConfig,
    examples_per_file: int,
    max_lines: int,
    exclude_roots: Sequence[str | Path] = (),
) -> None:
    """Persist corpus membership, file splits and random generation settings."""
    payload = {
        "seed": seed,
        "examples_per_file": examples_per_file,
        "max_lines": max_lines,
        "mutation_config": {
            "mutation_rate": config.mutation_rate,
            "min_mutations": config.min_mutations,
            "max_mutations": config.max_mutations,
            "mutation_rates": dict(config.mutation_rates),
        },
        "corpus_files": [str(Path(path).resolve()) for path in sorted(source_files)],
        "splits": {
            name: [str(Path(path).resolve()) for path in paths]
            for name, paths in split_files.items()
        },
        "training_prohibited_roots": ["dataset/original", "dataset/modified", "eval_dataset"],
        "explicit_exclusion_roots": [str(Path(path).resolve()) for path in exclude_roots],
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _apply_mutation(
    lines: list[SourceLine],
    operation: str,
    rng: random.Random,
) -> MutationEvent | None:
    if not lines:
        lines.append(SourceLine(None, ""))
    eligible = [index for index, line in enumerate(lines) if line.original_id is not None]
    if operation in ("insert_line", "duplicate_line", "duplicate_block"):
        pass
    elif not eligible:
        return None

    if operation == "insert_line":
        index = rng.randrange(len(lines) + 1)
        lines.insert(index, SourceLine(None, _inserted_content(lines, rng)))
        return MutationEvent(operation, ())

    if operation == "delete_line":
        index = rng.choice(eligible)
        original_id = lines.pop(index).original_id
        return MutationEvent(operation, (original_id,))

    if operation in ("move_line", "move_block"):
        block_size = 1 if operation == "move_line" else min(rng.randint(2, 4), len(lines))
        if len(lines) <= block_size:
            return None
        start = rng.randrange(len(lines) - block_size + 1)
        block = lines[start : start + block_size]
        del lines[start : start + block_size]
        destination = rng.randrange(len(lines) + 1)
        lines[destination:destination] = block
        return MutationEvent(
            operation, tuple(line.original_id for line in block if line.original_id is not None)
        )

    if operation in ("duplicate_line", "duplicate_block"):
        block_size = 1 if operation == "duplicate_line" else min(rng.randint(2, 4), len(lines))
        start = rng.randrange(len(lines) - block_size + 1)
        original_block = lines[start : start + block_size]
        copied = [SourceLine(None, item.content) for item in original_block]
        destination = rng.randrange(len(lines) + 1)
        lines[destination:destination] = copied
        return MutationEvent(
            operation,
            tuple(line.original_id for line in original_block if line.original_id is not None),
        )

    index = rng.choice(eligible)
    line = lines[index]
    original_id = line.original_id
    if operation == "modify_line":
        peer_lines = [other for other in lines if other is not line]
        if peer_lines and rng.random() < 0.45:
            # Preserve identity while producing duplicate text. This models
            # realistic edits that make two distinct source lines look alike.
            line.content = rng.choice(peer_lines).content
        else:
            line.content = _modify_content(line.content, rng)
    elif operation == "rename_identifier":
        line.content = _rename_identifier(line.content, rng)
    elif operation == "modify_expression":
        line.content = _modify_expression(line.content, rng)
    elif operation == "modify_whitespace":
        line.content = _modify_whitespace(line.content, rng)
    else:
        return None
    return MutationEvent(operation, (original_id,))


def _inserted_content(lines: Sequence[SourceLine], rng: random.Random) -> str:
    identifiers = [
        match.group(0) for line in lines for match in re.finditer(r"\b[A-Za-z_]\w*\b", line.content)
    ]
    if identifiers:
        return f"{rng.choice(identifiers)} = {rng.randint(0, 99)};"
    return f"synthetic_value_{rng.randint(0, 999)}"


def _modify_content(content: str, rng: random.Random) -> str:
    match = re.search(r"\b\d+\b", content)
    if match:
        return (
            content[: match.start()]
            + str(int(match.group(0)) + rng.randint(1, 9))
            + content[match.end() :]
        )
    suffix = f"_changed_{rng.randint(0, 99)}"
    identifier = re.search(r"\b[A-Za-z_]\w*\b", content)
    if identifier:
        return content[: identifier.end()] + suffix + content[identifier.end() :]
    return content + suffix


def _rename_identifier(content: str, rng: random.Random) -> str:
    identifiers = list(re.finditer(r"\b[A-Za-z_]\w*\b", content))
    if not identifiers:
        return _modify_content(content, rng)
    selected = rng.choice(identifiers)
    replacement = f"{selected.group(0)}_renamed"
    return content[: selected.start()] + replacement + content[selected.end() :]


def _modify_expression(content: str, rng: random.Random) -> str:
    number = re.search(r"\b\d+\b", content)
    if number:
        return content[: number.start()] + str(int(number.group(0)) + 1) + content[number.end() :]
    operator = re.search(r"(?<![=!<>])(?:\+|-|\*|/|==|!=|<=|>=|=)(?![=])", content)
    if operator:
        choices = [
            candidate for candidate in ("+", "-", "*", "/") if candidate != operator.group(0)
        ]
        replacement = rng.choice(choices)
        return content[: operator.start()] + replacement + content[operator.end() :]
    return _modify_content(content, rng)


def _modify_whitespace(content: str, rng: random.Random) -> str:
    if re.search(r"\s", content):
        return re.sub(r"\s+", lambda match: " " * rng.randint(0, 3), content, count=1)
    if content:
        return content[:1] + " " + content[1:]
    return " "


def _stable_seed(seed: int, split_name: str, source_id: str, version: int) -> int:
    # Avoid Python's process-randomized hash() so dataset generation is stable.
    value = f"{seed}|{split_name}|{source_id}|{version}"
    accumulator = 2166136261
    for byte in value.encode("utf-8"):
        accumulator = ((accumulator ^ byte) * 16777619) & 0xFFFFFFFF
    return accumulator
