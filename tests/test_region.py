import unittest
from src.bonus.voting import vote


class RegionTests(unittest.TestCase):
    def test_large_region_has_one_vote(self):
        self.assertEqual(
            vote(
                {
                    "seeds": [1, 2, 3, 5, 7],
                    "candidates": {
                        "large": {"hits": [(i, 0, 0) for i in (1, 2, 3)]},
                        "small": {"hits": [(5, 0, 0), (7, 0, 0)]},
                    },
                }
            ),
            "small",
        )

    def test_added_lines_use_neighbors(self):
        self.assertEqual(
            vote(
                {
                    "seeds": [],
                    "candidates": {"near": {"hits": [(1, 1, 0)]}, "far": {"hits": [(2, 3, 0)]}},
                }
            ),
            "near",
        )

    def test_tie(self):
        self.assertIsNone(
            vote(
                {
                    "seeds": [1, 2],
                    "candidates": {"first": {"hits": [(1, 0, 0)]}, "second": {"hits": [(2, 0, 0)]}},
                }
            )
        )

    def test_no_candidates(self):
        self.assertIsNone(vote({"seeds": [], "candidates": {}}))
