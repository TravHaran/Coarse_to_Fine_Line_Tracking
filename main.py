from src.main.coarse_to_fine import CoarseToFineEngine


def main():

    engine = CoarseToFineEngine()

    test_cases = [
        {
            "name": "Modified and moved statement",
            "old_lines": [
                "void increment() {",
                "count++;",
                "}"
            ],
            "new_lines": [
                "int limit = 100;",
                "void increment() {",
                "count += 1;",
                "}"
            ],
            "accepted": {1: 2},
            "uncertain": {2, 3},
            "expected": {2: 3}
        },
        {
            "name": "Unrelated replacement",
            "old_lines": [
                "void foo() {",
                "count++;"
            ],
            "new_lines": [
                "void foo() {",
                "return false;"
            ],
            "accepted": {1: 1},
            "uncertain": {2},
            "expected": {}
        },
        {
            "name": "Identical content left for duplicate recovery",
            "old_lines": [
                "void foo() {",
                "}"
            ],
            "new_lines": [
                "void foo() {",
                "}"
            ],
            "accepted": {1: 1},
            "uncertain": {2},
            "expected": {}
        },
        {
            "name": "No supporting anchors",
            "old_lines": [
                "count++;"
            ],
            "new_lines": [
                "count += 1;"
            ],
            "accepted": {},
            "uncertain": {1},
            "expected": {}
        },
        {
            "name": "Modified variable assignment",
            "old_lines": [
                "void foo() {",
                "int total = 10;"
            ],
            "new_lines": [
                "void foo() {",
                "int total = 20;"
            ],
            "accepted": {1: 1},
            "uncertain": {2},
            "expected": {2: 2}
        },
        {
            "name": "Reserved destination",
            "old_lines": [
                "void foo() {",
                "count++;",
                "count += 1;"
            ],
            "new_lines": [
                "void foo() {",
                "count += 1;"
            ],
            "accepted": {1: 1, 3: 2},
            "uncertain": {2},
            "expected": {}
        },
        {
            "name": "Empty source content",
            "old_lines": [
                "void foo() {",
                ""
            ],
            "new_lines": [
                "void foo() {",
                "count++;"
            ],
            "accepted": {1: 1},
            "uncertain": {2},
            "expected": {}
        },
        {
            "name": "Deleted conditional statement",
            "old_lines": [
                "for (int i = 2; i < cost.size(); i++){",
                "if(dp[i-2] <= dp[i-1]){"
            ],
            "new_lines": [
                "for (int i = 2; i < cost.size(); i++){",
                "dp.push_back(min(dp[i - 1], dp[i - 2]) + cost[i]);"
            ],
            "accepted": {1: 1},
            "uncertain": {2},
            "expected": {}
        }
    ]

    passed = 0
    failed = 0

    print("=" * 60)
    print("MODIFIED-LINE RECOVERY TESTS")
    print("=" * 60)

    for index, test in enumerate(test_cases, 1):

        result = engine.recover_modified_lines(
            test["old_lines"],
            test["new_lines"],
            test["accepted"],
            test["uncertain"]
        )

        print(f"\nTEST {index}: {test['name']}")
        print(f"Expected: {test['expected']}")
        print(f"Actual:   {result}")

        if result == test["expected"]:
            print("Result: PASS")
            passed += 1
        else:
            print("Result: FAIL")
            failed += 1

        print("-" * 60)

    print("\nTEST SUMMARY")
    print("=" * 60)
    print(f"Total tests: {len(test_cases)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Success rate: {passed / len(test_cases) * 100:.2f}%")

    if failed == 0:
        print("\nAll tests passed!")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()