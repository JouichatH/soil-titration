import unittest

import numpy as np
from scipy.cluster.hierarchy import is_valid_linkage

from demo import simulate
from interpret import curve_summary, spectral_tree
from study import design, study


class StudyTests(unittest.TestCase):
    def test_signatures(self):
        scans, rows = simulate(20)
        spectral = design(scans, rows, "spectral", step=100)
        hybrid = design(scans, rows, "hybrid", step=100)
        self.assertNotIn("initial_ph", spectral)
        self.assertIn("initial_ph", hybrid)
        self.assertTrue(is_valid_linkage(spectral_tree(hybrid)))
        np.testing.assert_allclose(hybrid.dose, 0.1936 * rows.volume_ml)

    def test_assessments(self):
        scans, rows = simulate(22)
        _, scores, out = study(scans, rows, "spectral", "PLSR", trials=1, step=150)
        self.assertTrue(out.prediction_b.notna().all())
        self.assertTrue((out.prediction_a.notna().groupby(rows.soil_id).nunique() == 1).all())
        self.assertTrue(np.isfinite(scores["A"]["rmse"]))
        self.assertEqual(len(curve_summary(out)), 22)

    def test_tree_explanations_sum_to_prediction(self):
        try:
            import shap  # noqa: F401
        except ImportError:
            self.skipTest("Install requirements-analysis.txt for SHAP.")
        from xgboost import XGBRegressor
        from interpret import explain_fold
        import pandas as pd

        rng = np.random.default_rng(0)
        x = pd.DataFrame(rng.normal(size=(30, 5)), columns=list("abcde"))
        model = XGBRegressor(n_estimators=3, n_jobs=1).fit(x.iloc[:20], rng.normal(size=20))
        result = explain_fold(0, model, x.iloc[:20], x.iloc[20:])
        np.testing.assert_allclose(
            result.base_values + result.values.sum(1), model.predict(x.iloc[20:]), atol=1e-6
        )
