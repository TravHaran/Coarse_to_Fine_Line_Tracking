"""Inspect individual judge votes for group dataset mismatches."""

from collections import Counter, defaultdict

from .coarse_to_fine import CoarseToFineEngine
from .dataset_loader import load_dataset
from .normalize import normalize_file


def diagnose_failures(engine, pair):

    old_lines = normalize_file(str(pair.old_file))
    new_lines = normalize_file(str(pair.new_file))

    line_predictions = engine.collect_line_predictions(old_lines, new_lines)

    token_predictions = engine.collect_token_predictions(old_lines, new_lines)

    all_predictions = {**line_predictions, **token_predictions}

    mapping, _, _ = engine.diff(old_lines, new_lines)

    reverse_mapping = defaultdict(list)
    for old, new in mapping.items():
        reverse_mapping[new].append(old)

    print(f"\n{'=' * 60}")
    print(f"Dataset: {pair.name}")
    print(f"{'=' * 60}")

    for old_line, expected in pair.ground_truth:
        if old_line == -1:
            continue

        predicted = mapping.get(old_line, -1)

        if predicted == expected:
            continue

        print(f"\nOld line: {old_line}")
        print(f"Content: {old_lines[old_line - 1]}")

        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")

        if expected > 0:
            print(f"Expected content: {new_lines[expected - 1]}")

        votes = Counter()
        abstentions = 0

        for judge_name, predictions in all_predictions.items():
            candidate = predictions.get(old_line)

            print(f"  {judge_name}: {candidate}")

            if candidate is None:
                abstentions += 1
            else:
                votes[candidate] += 1

        print(f"Candidate votes: {dict(votes)}")
        print(f"Correct candidate votes: {votes[expected]}")
        print(f"Abstentions: {abstentions}")
        print(f"Active judges: {len(all_predictions) - abstentions}")

        if expected in reverse_mapping:
            print(f"Expected destination occupied by old lines {reverse_mapping[expected]}")

        print("-" * 40)


def main():

    engine = CoarseToFineEngine()
    pairs = load_dataset("dataset/mappings")

    for pair in pairs:
        diagnose_failures(engine, pair)


if __name__ == "__main__":
    main()
