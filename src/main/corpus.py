"""Collect training sources and keep source files disjoint across splits."""

import random
import sysconfig
from collections.abc import Sequence
from pathlib import Path


def collect_source_files(
    roots: Sequence[str | Path] | None = None,
    extensions: Sequence[str] = (".py",),
    exclude_roots: Sequence[str | Path] = (),
    max_files: int | None = None,
) -> list[Path]:
    """Collect source files without importing or executing them.

    With no roots, Python standard-library source is discovered using
    ``sysconfig``. Callers can supply additional roots and extensions for
    Java/C/C++ corpora. Test trees, virtual environments, caches, and the
    current repository's evaluation dataset are excluded by default.
    """
    selected_roots = [
        Path(root).expanduser().resolve() for root in (roots or [sysconfig.get_paths()["stdlib"]])
    ]
    excluded = [Path(root).expanduser().resolve() for root in exclude_roots]
    excluded.extend(_default_exclusions())
    allowed_extensions = {
        extension if extension.startswith(".") else f".{extension}" for extension in extensions
    }

    candidates: set[Path] = set()
    for root in selected_roots:
        paths = [root] if root.is_file() else root.rglob("*")
        for path in paths:
            if not path.is_file() or path.suffix.lower() not in allowed_extensions:
                continue
            resolved = path.resolve()
            if any(resolved.is_relative_to(excluded_root) for excluded_root in excluded):
                continue
            parts = {part.lower() for part in resolved.parts}
            if parts & {
                "__pycache__",
                "site-packages",
                "dist-packages",
                ".venv",
                "venv",
                "node_modules",
            }:
                continue
            if path.name.startswith("test_") or path.name.endswith("_test.py"):
                continue
            candidates.add(resolved)

    result = sorted(candidates)
    if max_files is not None:
        if max_files < 1:
            raise ValueError("max_files must be positive")
        result = result[:max_files]
    return result


def split_corpus_files(
    source_files: Sequence[str | Path],
    seed: int = 42,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, list[Path]]:
    """Split by unique original source file before generating any mutations."""
    total_ratio = train_ratio + validation_ratio + test_ratio
    if any(ratio <= 0 for ratio in (train_ratio, validation_ratio, test_ratio)):
        raise ValueError("all split ratios must be positive")
    if abs(total_ratio - 1.0) > 1e-8:
        raise ValueError("split ratios must sum to 1")
    files = sorted({Path(path).expanduser().resolve() for path in source_files})
    if len(files) < 3:
        raise ValueError(
            "at least three distinct source files are required for train/validation/test splits"
        )

    random.Random(seed).shuffle(files)
    train_end = min(max(1, int(len(files) * train_ratio)), len(files) - 2)
    validation_end = min(
        max(train_end + 1, int(len(files) * (train_ratio + validation_ratio))),
        len(files) - 1,
    )
    return {
        "train": files[:train_end],
        "validation": files[train_end:validation_end],
        "test": files[validation_end:],
    }


def _default_exclusions() -> list[Path]:
    repository = Path(__file__).resolve().parents[2]
    return [
        repository / "dataset",
        repository / "eval_dataset",
        repository / ".venv",
        repository / "venv",
    ]
