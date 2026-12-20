from .coarse_to_fine import CoarseToFineEngine
from .dataset_loader import load_dataset
from .normalize import normalize_file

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

def main():

    engine = CoarseToFineEngine()
    pairs = load_dataset("dataset/mappings")

    for pair in pairs:

        old_lines = normalize_file(str(pair.old_file))
        new_lines = normalize_file(str(pair.new_file))

        predictions = engine.collect_line_predictions(
            old_lines, new_lines
        )

        accepted, uncertain = engine.confidence_gate(
            old_lines, new_lines, predictions
        )

        print(f"\nDataset: {pair.name}")
        print(f"Total lines: {len(old_lines)}")
        print(f"Accepted: {len(accepted)}")
        print(f"Uncertain: {len(uncertain)}")
        correct, incorrect = evaluate_accepted(
            accepted, pair.ground_truth
        )

        evaluated = correct + incorrect

        precision = (
            correct / evaluated * 100
            if evaluated else None
        )

        acceptance_rate = (
            len(accepted) / len(old_lines) * 100
            if old_lines else 0
        )

        print(f"Correct accepted: {correct}")
        print(f"Incorrect accepted: {incorrect}")
        print(
            f"Precision: {precision:.2f}%"
            if precision is not None
            else "Precision: N/A"
        )
        print(f"Acceptance rate: {acceptance_rate:.2f}%")


if __name__ == "__main__":
    main()