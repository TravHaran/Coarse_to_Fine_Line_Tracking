from src.main.diff_engine import validate_result


def main():

    tests = [
        {
            "name": "Valid one-to-one mapping",
            "old": ["a", "b"],
            "new": ["a", "b"],
            "result": ({1: 1, 2: 2}, [], []),
            "allow": False,
            "expected": True
        },
        {
            "name": "Valid multiline consolidation",
            "old": [
                "calculate(",
                "price,",
                "tax);"
            ],
            "new": [
                "calculate(price, tax);"
            ],
            "result": ({1: 1, 2: 1, 3: 1}, [], []),
            "allow": True,
            "expected": True
        },
        {
            "name": "Consolidation disabled",
            "old": [
                "calculate(",
                "price,",
                "tax);"
            ],
            "new": [
                "calculate(price, tax);"
            ],
            "result": ({1: 1, 2: 1, 3: 1}, [], []),
            "allow": False,
            "expected": False
        },
        {
            "name": "Unrelated lines sharing destination",
            "old": ["x++;", "y++;"],
            "new": ["x++;"],
            "result": ({1: 1, 2: 1}, [], []),
            "allow": True,
            "expected": False
        },
        {
            "name": "Non-contiguous consolidation",
            "old": ["foo(", "x++;", "a);"],
            "new": ["foo(a);"],
            "result": ({1: 1, 3: 1}, [2], []),
            "allow": True,
            "expected": False
        },
        {
            "name": "Invalid destination",
            "old": ["x++;"],
            "new": ["x++;"],
            "result": ({1: 2}, [], [1]),
            "allow": True,
            "expected": False
        },
        {
            "name": "Missing original line",
            "old": ["a", "b"],
            "new": ["a"],
            "result": ({1: 1}, [], []),
            "allow": True,
            "expected": False
        },
        {
            "name": "Valid deletion",
            "old": ["a", "b"],
            "new": ["a"],
            "result": ({1: 1}, [2], []),
            "allow": True,
            "expected": True
        },
        {
            "name": "Matched and unmatched overlap",
            "old": ["a"],
            "new": ["a"],
            "result": ({1: 1}, [1], []),
            "allow": True,
            "expected": False
        },
        {
            "name": "Empty files",
            "old": [],
            "new": [],
            "result": ({}, [], []),
            "allow": True,
            "expected": True
        }
    ]

    passed = 0

    print("=" * 60)
    print("CONSOLIDATION VALIDATION TESTS")
    print("=" * 60)

    for index, test in enumerate(tests, 1):

        print(f"\nTEST {index}: {test['name']}")

        try:

            validate_result(
                test["result"],
                len(test["old"]),
                len(test["new"]),
                allow_consolidation=test["allow"],
                old_lines=test["old"],
                new_lines=test["new"]
            )

            valid = True

        except ValueError as error:

            valid = False
            print(f"Validation message: {error}")

        print(f"Expected validity: {test['expected']}")
        print(f"Actual validity: {valid}")

        if valid == test["expected"]:
            print("Result: PASS")
            passed += 1
        else:
            print("Result: FAIL")

        print("-" * 60)

    print("\nTEST SUMMARY")
    print("=" * 60)
    print(f"Total tests: {len(tests)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(tests) - passed}")
    print(f"Success rate: {passed / len(tests) * 100:.2f}%")

    if passed == len(tests):
        print("\nAll tests passed!")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()