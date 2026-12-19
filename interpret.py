"""Curve-level diagnostics and held-out SHAP explanations for study.py."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.optimize import curve_fit


def mitscherlich(dose, amplitude, rate):
    return amplitude * -np.expm1(-rate * dose)


def curve_summary(predictions):
    """One record per soil. Keep failed fits visible."""
    records = []
    for soil, group in predictions.groupby("soil_id"):
        y = (group.ph - group.initial_ph).to_numpy()
        p = group.prediction_b.to_numpy()
        dose = group.dose.to_numpy()
        rmse = np.sqrt(np.mean((p - y) ** 2))
        row = dict(
            soil_id=soil,
            dose=dose.max(),
            rmse=rmse,
            nrmse=100 * rmse / y.max() if y.max() > 0 else np.nan,
        )
        if "clay" in group:
            row["clay"] = group.clay.iloc[0]
        for name, z in [("observed", y), ("predicted", p)]:
            try:
                params, _ = curve_fit(
                    mitscherlich,
                    dose,
                    z,
                    p0=[max(0.1, z.max()), 0.1],
                    bounds=(0, np.inf),
                    maxfev=5000,
                )
            except (ValueError, RuntimeError):
                params = (np.nan, np.nan)
            row[name + "_amplitude"], row[name + "_rate"] = params
        records.append(row)
    return pd.DataFrame(records)


def error_trends(summary):
    """Separate smooth terms and a tensor interaction for dose and clay."""
    from pygam import LinearGAM, s, te

    x = summary[["dose", "clay"]].to_numpy(float)
    y = summary.nrmse.to_numpy(float)
    if not np.isfinite(np.c_[x, y]).all():
        raise ValueError("Resolve missing covariates or undefined NRMSE explicitly.")
    model = LinearGAM(s(0) + s(1) + te(0, 1)).fit(x, y)
    change = {}
    for i, name in enumerate(["dose", "clay"]):
        pair = np.tile(np.median(x, axis=0), (2, 1))
        pair[:, i] = np.percentile(x[:, i], [5, 95])
        change[name] = float(np.diff(model.predict(pair))[0])
    return model, change


def spectral_tree(x):
    """Ward clustering of normalized bands, then attach dose and pH separately."""
    mir = x.filter(regex="^mir_")
    z = mir.to_numpy().T
    z = z - z.mean(1, keepdims=True)
    z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    tree = linkage(z, method="ward")
    extra = x.shape[1] - len(z)
    if list(x.columns[extra:]) != list(mir.columns):
        raise ValueError("Keep dose and initial pH before all bands.")
    tree[:, :2] += extra
    for j in range(extra):
        top = len(tree) + x.shape[1] - 1
        tree = np.vstack([tree, [top, j, tree[-1, 2] + 1, len(z) + j + 1]])
    return tree


def explain_fold(fold, model, train, test):
    """Return per-observation explanations with backgrounds drawn only from training."""
    import shap

    if hasattr(model, "get_booster"):
        # The native XGBoost TreeSHAP output ends with the base value.
        from xgboost import DMatrix

        values = model.get_booster().predict(DMatrix(test), pred_contribs=True)
        return shap.Explanation(
            values=values[:, :-1],
            base_values=values[:, -1],
            data=test.to_numpy(),
            feature_names=list(test.columns),
        )
    if not any(c.startswith("mir_") for c in train):
        return shap.TreeExplainer(model)(test)
    if fold != 0:
        return None
    n = min(50, len(test))
    ranked = test.sort_values("dose")
    rng = np.random.default_rng(42)
    positions = [rng.choice(ix) for ix in np.array_split(np.arange(len(test)), n)]
    query = ranked.iloc[positions]
    mask = shap.maskers.Partition(
        train.sample(min(len(train), 100), random_state=42), clustering=spectral_tree(train)
    )

    def predict(array):
        return np.asarray(model.predict(pd.DataFrame(array, columns=train.columns))).ravel()

    return shap.Explainer(predict, mask, algorithm="partition")(query)
