"""Run from the repository root: python3 -m src.main.combined_benchmark --detailed"""
import argparse
import csv
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

from .coarse_to_fine import CoarseToFineEngine
from .dataset_loader import DatasetPair, load_dataset
from .diff_engine import validate_result
from .normalize import normalize_file


def instructor_pairs(folder):
    """Each target's ORIG refers to version 1. Repeated NEW values are valid."""
    for path in sorted(folder.glob("*.xml")):
        root = ET.parse(path).getroot()
        if root.tag != "TEST":
            raise ValueError(f"Unexpected XML format in {path}")
        for version in root.findall("VERSION"):
            number = int(version.attrib["NUMBER"])
            if number == 1:
                continue
            labels = tuple(
                (int(row.attrib["ORIG"]), int(row.attrib["NEW"]))
                for row in version.findall("LOCATION")
            )
            pair = DatasetPair(
                name=f"{path.stem} 1->{number}",
                mapping_file=path,
                old_file=folder / f"{path.stem}_1.java",
                new_file=folder / f"{path.stem}_{number}.java",
                ground_truth=labels,
            )
            yield pair, version.attrib["CHECKED"].upper() == "TRUE"


def score_pair(engine, pair):
    old = normalize_file(str(pair.old_file))
    new = normalize_file(str(pair.new_file))
    result = engine.diff(old, new)
    validate_result(
        result,
        len(old),
        len(new),
        allow_consolidation=isinstance(
            engine, CoarseToFineEngine
        ),
        old_lines=old,
        new_lines=new
    )
    mapping, _, _ = result
    seen = set()
    for source, expected in pair.ground_truth:
        if source == -1:  # Insertions have no old line to track.
            continue
        if source in seen or not 1 <= source <= len(old):
            raise ValueError(f"{pair.name}: invalid or repeated old line {source}")
        seen.add(source)
        if expected != -1 and not 1 <= expected <= len(new):
            raise ValueError(f"{pair.name}: invalid target {expected}")
        predicted = mapping.get(source, -1)
        if predicted == expected:
            status = "correct"
        elif expected == -1:
            status = "spurious"
        elif predicted == -1:
            status = "elimination"
        else:
            status = "change"
        yield source, expected, predicted, status


def report(name, counts):
    total = sum(counts.values())
    correct = counts["correct"]
    if not total:
        raise ValueError(f"No annotations found for {name}")
    print(f"{name:<39} {total:5} {correct:7} {total-correct:9} {correct/total:9.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detailed", action="store_true", help="Show mismatches")
    parser.add_argument("--csv", type=Path, help="Write all annotated predictions to a new CSV")
    args = parser.parse_args()
    if args.csv and args.csv.exists():
        parser.error(f"{args.csv} already exists. Choose a fresh filename.")

    group = [(pair, None) for pair in load_dataset("dataset/mappings")]
    instructor = list(instructor_pairs(Path("eval_dataset/eclipseTest")))
    engine = CoarseToFineEngine()
    totals = {"Group": Counter(), "Instructor": Counter()}
    checked_only = Counter()
    rows = []

    for dataset, pairs in [("Group", group), ("Instructor", instructor)]:
        print(f"\n{dataset} ({len(pairs)} comparisons)")
        print(f"{'Case':<39} {'Total':>5} {'Correct':>7} {'Incorrect':>9} {'Accuracy':>9}")
        for pair, checked in pairs:
            counts = Counter()
            for source, expected, predicted, status in score_pair(engine, pair):
                counts[status] += 1
                rows.append((dataset, pair.name, checked, source, expected, predicted, status))
            report(pair.name, counts)
            totals[dataset].update(counts)
            if checked:
                checked_only.update(counts)
        report(dataset, totals[dataset])

    print("\nSummary")
    print(f"{'Dataset':<39} {'Total':>5} {'Correct':>7} {'Incorrect':>9} {'Accuracy':>9}")
    for dataset, counts in totals.items():
        report(dataset, counts)
    report("Instructor (checked subset)", checked_only)
    report("Combined (group + all instructor)", totals["Group"] + totals["Instructor"])
    if args.detailed:
        for dataset, name, _, source, expected, predicted, status in rows:
            if status != "correct":
                print(f"{dataset} / {name}: old {source}, expected {expected}, "
                      f"predicted {predicted} ({status})")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["dataset", "case", "checked", "old", "expected", "predicted", "status"])
            writer.writerows(rows)
        print(f"Saved {args.csv}")


if __name__ == "__main__":
    main()
