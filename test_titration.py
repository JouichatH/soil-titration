import unittest

import numpy as np

from demo import simulate
from spectra import resample, sg1_snv, snv
from titration import evaluate, split_soils


class SpectraTests(unittest.TestCase):
    def test_descending_instrument_axis(self):
        data = resample([3, 2, 1], [[30, 20, 10]], [1, 1.5, 2])
        np.testing.assert_allclose(data, [[10, 15, 20]])

    def test_no_extrapolation(self):
        with self.assertRaises(ValueError):
            resample([1, 2], [[0, 1]], [1, 3])

    def test_each_scan_is_processed_independently(self):
        grid = np.arange(25)
        scan = np.sin(grid / 4)
        result = sg1_snv([scan, 2 * scan + 3], grid)
        np.testing.assert_allclose(result[0], result[1], atol=1e-12)
        np.testing.assert_allclose(result.mean(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(result.std(axis=1), 1)

    def test_flat_scan(self):
        with self.assertRaises(ValueError):
            snv([[1, 1, 1]])


class TitrationTests(unittest.TestCase):
    def test_whole_curves_stay_together(self):
        _, readings = simulate()
        train, test = split_soils(readings.iloc[3:])
        self.assertTrue(set(train.soil_id).isdisjoint(test.soil_id))
        self.assertEqual(len(train) + len(test), len(readings) - 3)

    def test_test_outcomes_cannot_change_predictions(self):
        scans, readings = simulate(30)
        first = evaluate(scans, readings)
        readings.loc[first.index, "ph"] += 1
        second = evaluate(scans.iloc[::-1], readings)
        self.assertEqual(len(first), 60)
        self.assertTrue(np.isfinite(first.predicted_ph).all())
        np.testing.assert_allclose(first.predicted_ph, second.predicted_ph)
