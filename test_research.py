import unittest

import numpy as np
import pandas as pd

from research import CATEGORICAL, NUMERIC, discrimination_intervals, unique_records


class ResearchTests(unittest.TestCase):
    def test_duplicate_records_use_binary_endpoint(self):
        features = dict.fromkeys(CATEGORICAL + NUMERIC, 1)
        frame = pd.DataFrame([{**features, "num": 1}, {**features, "num": 4}])
        predictors, outcome = unique_records(frame)
        self.assertEqual(len(predictors), 1)
        self.assertEqual(outcome.tolist(), [1])
        frame.loc[1, "num"] = 0
        with self.assertRaisesRegex(ValueError, "Conflicting labels"):
            unique_records(frame)

    def test_discrimination_intervals_are_reproducible(self):
        outcome = [0, 1, 0, 1]
        probabilities = np.array([0.1, 0.9, 0.2, 0.8])
        result = discrimination_intervals(outcome, probabilities, repeats=20)
        self.assertEqual(result, discrimination_intervals(outcome, probabilities, repeats=20))
        for interval in result.values():
            self.assertEqual(interval, {"lower": 1.0, "upper": 1.0})
