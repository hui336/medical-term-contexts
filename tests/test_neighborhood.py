import unittest

import numpy as np

from term_contexts.neighborhood import compare, select_neighbors


class NeighborhoodTests(unittest.TestCase):
    def test_each_side_selects_its_own_neighbors(self):
        ids = ["a", "b", "c", "d", "e"]
        profiles = {"zh": np.array([0.9, 0.8, 0.7, 0.4, 0.1]),
                    "en": np.array([0.6, 0.3, 0.8, 0.9, 0.1])}
        forms = {"zh": ["甲", "乙", "丙", "丁", "戊"], "en": ids}
        values, selected, status = compare(profiles, ids, forms, k=3)
        self.assertEqual((selected, status), ({"zh": [0, 1, 2], "en": [3, 2, 0]}, "ok"))
        for r, ix in zip(values, selected.values()):
            self.assertAlmostEqual(r, np.corrcoef(profiles["zh"][ix], profiles["en"][ix])[0, 1])

    def test_deduplicate_before_cutoff_and_break_ties_by_id(self):
        ids = ["c", "b", "a", "d"]
        self.assertEqual(select_neighbors([0.8, 0.9, 0.9, 0.3], ids, ["x", "s", "s", "y"], 3),
                         [2, 0, 3])

    def test_constant_profile_has_no_correlation(self):
        ids = ["a", "b", "c"]
        values, _, status = compare({"zh": np.ones(3), "en": np.arange(3)}, ids,
                                    {"zh": ids, "en": ids}, k=2)
        self.assertEqual((values, status), ((None, None), "constant_profile"))
