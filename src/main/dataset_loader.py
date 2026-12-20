"""Load XML line-mapping datasets without altering their annotations."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

GroundTruthMapping = tuple[int, int]


@dataclass(frozen=True)
class DatasetPair:
    """One old/new source pair and its ordered XML ground-truth annotations."""

    name: str
    mapping_file: Path
    old_file: Path
    new_file: Path
    ground_truth: tuple[GroundTruthMapping, ...]

    @property
    def old_line_count(self) -> int:
        return len(self.old_file.read_text(encoding="utf-8").splitlines())

    @property
    def new_line_count(self) -> int:
        return len(self.new_file.read_text(encoding="utf-8").splitlines())


def load_dataset(mappings_dir: str | Path) -> list[DatasetPair]:
    """Read and validate every ``*.xml`` mapping file in a directory.

    Source paths are resolved relative to each XML file. ``-1`` is accepted as
    a missing-side sentinel; the same sentinel can occur in multiple rows.
    Positive source and target line numbers must each be unique.
    """
    directory = Path(mappings_dir).expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Mapping directory does not exist: {directory}")

    pairs: list[DatasetPair] = []
    for mapping_file in sorted(directory.glob("*.xml")):
        try:
            root = ET.parse(mapping_file).getroot()
        except ET.ParseError as error:
            raise ValueError(f"Malformed XML in {mapping_file}: {error}") from error

        if root.tag != "lineMapping":
            raise ValueError(
                f"Unexpected XML root <{root.tag}> in {mapping_file}; expected <lineMapping>"
            )
        old_attr = root.get("oldFile")
        new_attr = root.get("newFile")
        if not old_attr or not new_attr:
            raise ValueError(f"{mapping_file} must define oldFile and newFile")

        old_file = (mapping_file.parent / old_attr).resolve()
        new_file = (mapping_file.parent / new_attr).resolve()
        for source_file in (old_file, new_file):
            if not source_file.is_file():
                raise FileNotFoundError(
                    f"Source file referenced by {mapping_file} not found: {source_file}"
                )

        old_count = len(old_file.read_text(encoding="utf-8").splitlines())
        new_count = len(new_file.read_text(encoding="utf-8").splitlines())
        annotations: list[GroundTruthMapping] = []
        seen_pairs: set[GroundTruthMapping] = set()
        seen_old: set[int] = set()
        seen_new: set[int] = set()

        for index, element in enumerate(list(root), start=1):
            if element.tag != "mapping":
                raise ValueError(
                    f"Unexpected <{element.tag}> element in {mapping_file}; expected <mapping>"
                )
            old_raw = element.get("oldLine")
            new_raw = element.get("newLine")
            try:
                old_line = int(old_raw) if old_raw is not None else None
                new_line = int(new_raw) if new_raw is not None else None
            except ValueError as error:
                raise ValueError(
                    f"Invalid line number in {mapping_file}, mapping {index}"
                ) from error
            if old_line is None or new_line is None or (old_line == -1 and new_line == -1):
                raise ValueError(f"Malformed mapping {index} in {mapping_file}")
            if old_line != -1 and not 1 <= old_line <= old_count:
                raise ValueError(f"Old line {old_line} is out of bounds in {mapping_file}")
            if new_line != -1 and not 1 <= new_line <= new_count:
                raise ValueError(f"New line {new_line} is out of bounds in {mapping_file}")

            annotation = (old_line, new_line)
            if annotation in seen_pairs:
                raise ValueError(f"Duplicate annotation {annotation} in {mapping_file}")
            if old_line != -1 and old_line in seen_old:
                raise ValueError(
                    f"Old line {old_line} is annotated more than once in {mapping_file}"
                )
            if new_line != -1 and new_line in seen_new:
                raise ValueError(
                    f"New line {new_line} is annotated more than once in {mapping_file}"
                )
            seen_pairs.add(annotation)
            if old_line != -1:
                seen_old.add(old_line)
            if new_line != -1:
                seen_new.add(new_line)
            annotations.append(annotation)

        pairs.append(
            DatasetPair(mapping_file.stem, mapping_file, old_file, new_file, tuple(annotations))
        )

    return pairs
