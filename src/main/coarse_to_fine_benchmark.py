from .coarse_to_fine import CoarseToFineEngine
from .dataset_loader import load_dataset
from .normalize import normalize_file
from collections import Counter

def diagnose_failures(engine, pair):

    old_lines = normalize_file(str(pair.old_file))
    new_lines = normalize_file(str(pair.new_file))

    line_predictions = engine.collect_line_predictions(
        old_lines, new_lines
    )

    token_predictions = engine.collect_token_predictions(
        old_lines, new_lines
    )

    all_predictions = {
        **line_predictions,
        **token_predictions
    }

    mapping, _, _ = engine.diff(old_lines, new_lines)

    reverse_mapping = {
        new: old for old, new in mapping.items()
    }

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
            print(
                f"Expected content: "
                f"{new_lines[expected - 1]}"
            )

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
            print(
                f"Expected destination occupied by "
                f"old line {reverse_mapping[expected]}"
            )

        print("-" * 40)

def evaluate_accepted(accepted, ground_truth):

    correct = 0
    incorrect = 0

    expected = {
        old: new
        for old, new in ground_truth
        if old > 0
    }

    for old_line, new_line in accepted.items():

        if old_line not in expected:
            continue

        if expected[old_line] == new_line:
            correct += 1
        else:
            incorrect += 1

            print(
                f"Incorrect mapping: {old_line} -> {new_line}, "
                f"expected {expected[old_line]}"
            )

    return correct, incorrect

# def main():

#     engine = CoarseToFineEngine()
#     pairs = load_dataset("dataset/mappings")

#     for pair in pairs:

#         old_lines = normalize_file(str(pair.old_file))
#         new_lines = normalize_file(str(pair.new_file))

#         predictions = engine.collect_line_predictions(
#             old_lines, new_lines
#         )

#         accepted, uncertain = engine.confidence_gate(
#             old_lines, new_lines, predictions
#         )

#         print(f"\nDataset: {pair.name}")
#         print(f"Total lines: {len(old_lines)}")
#         print(f"Accepted: {len(accepted)}")
#         print(f"Uncertain: {len(uncertain)}")
#         correct, incorrect = evaluate_accepted(
#             accepted, pair.ground_truth
#         )

#         evaluated = correct + incorrect

#         precision = (
#             correct / evaluated * 100
#             if evaluated else None
#         )

#         acceptance_rate = (
#             len(accepted) / len(old_lines) * 100
#             if old_lines else 0
#         )

#         print(f"Correct accepted: {correct}")
#         print(f"Incorrect accepted: {incorrect}")
#         print(
#             f"Precision: {precision:.2f}%"
#             if precision is not None
#             else "Precision: N/A"
#         )
#         print(f"Acceptance rate: {acceptance_rate:.2f}%")


def main():

    engine = CoarseToFineEngine()
    pairs = load_dataset("dataset/mappings")

    for pair in pairs:
        diagnose_failures(engine, pair)
        
        
if __name__ == "__main__":
    main()