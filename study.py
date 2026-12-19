"""Chemical, spectral and hybrid titration models with whole-soil validation."""

import numpy as np
import optuna
import pandas as pd
from cubist import Cubist
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from spectra import resample, sg1_snv, snv

CHEMISTRY = ["initial_ph", "organic_matter", "calcium_m3", "aluminum_m3"]


def design(scans, rows, inputs, step=1):
    """Apply only single-soil operations here. Fit learned scaling inside each fold."""
    if not scans.index.is_unique or rows.soil_id.isna().any() or step < 1:
        raise ValueError("One scan per soil, complete soil IDs and positive step required.")
    if (rows.volume_ml < 0).any() or (rows.groupby("soil_id").initial_ph.nunique() != 1).any():
        raise ValueError("Check cumulative volume and starting pH.")
    x = pd.DataFrame({"dose": rows.volume_ml.to_numpy() * 0.1936})
    if inputs == "chemical":
        x[CHEMISTRY] = rows[CHEMISTRY].to_numpy()
    elif inputs in ("spectral", "hybrid"):
        grid = np.arange(650, 3950.01, 1.5)
        scans = scans.loc[rows.soil_id.unique()]
        y = resample(scans.columns.to_numpy(float), scans.to_numpy(), grid)
        if inputs == "hybrid":
            x["initial_ph"] = rows.initial_ph.to_numpy()
            y = sg1_snv(y, grid)
        else:
            y = snv(y)
        mir = pd.DataFrame(
            y[:, ::step], index=scans.index, columns=[f"mir_{b:g}" for b in grid[::step]]
        )
        x = pd.concat([x, mir.loc[rows.soil_id].reset_index(drop=True)], axis=1)
    else:
        raise ValueError(inputs)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Missing predictors.")
    return x


def estimator(kind, t, max_pls):
    """Compact search ranges for the public implementation."""
    if kind == "RF":
        return RandomForestRegressor(
            n_estimators=t.suggest_int("trees", 50, 300, step=50),
            max_depth=t.suggest_int("depth", 3, 24),
            max_features=t.suggest_float("features", 0.4, 1),
            min_samples_leaf=t.suggest_int("leaf", 1, 10),
            min_samples_split=t.suggest_int("split", 2, 16),
            random_state=42,
            n_jobs=1,
        )
    if kind == "XGBoost":
        return XGBRegressor(
            n_estimators=t.suggest_int("trees", 50, 300, step=50),
            max_depth=t.suggest_int("depth", 2, 8),
            min_child_weight=t.suggest_float("child", 1, 10),
            learning_rate=t.suggest_float("rate", 0.01, 0.3, log=True),
            subsample=t.suggest_float("rows", 0.5, 1),
            colsample_bytree=t.suggest_float("columns", 0.5, 1),
            gamma=t.suggest_float("gamma", 0, 1),
            reg_alpha=t.suggest_float("l1", 1e-5, 1, log=True),
            reg_lambda=t.suggest_float("l2", 1e-3, 10, log=True),
            max_leaves=t.suggest_int("leaves", 4, 64),
            random_state=42,
            n_jobs=1,
        )
    if kind == "PLSR":
        return PLSRegression(n_components=t.suggest_int("components", 2, max_pls))
    if kind == "Cubist":
        return Cubist(
            n_committees=t.suggest_int("committees", 1, 20),
            neighbors=t.suggest_int("neighbors", 0, 9) or None,
            random_state=42,
        )
    raise ValueError(kind)


def fit_fold(model, x, y, train, test):
    a, b = x.iloc[train].copy(), x.iloc[test].copy()
    chemical = [c for c in CHEMISTRY if c in x]
    if chemical:
        scaler = StandardScaler()
        a[chemical] = scaler.fit_transform(a[chemical])
        b[chemical] = scaler.transform(b[chemical])
    model.fit(a, y[train])
    return model, a, b


def metrics(y, p):
    slope, intercept = np.polyfit(y, p, 1)
    rmse = root_mean_squared_error(y, p)
    iqr = np.percentile(y, 75) - np.percentile(y, 25)
    return dict(
        rmse=rmse,
        r2=r2_score(y, p),
        rpiq=iqr / rmse if rmse else np.nan,
        slope=slope,
        intercept=intercept,
        bias=np.mean(p - y),
    )


def study(scans, rows, inputs, kind, *, trials=100, step=1, explain=None):
    x = design(scans, rows, inputs, step)
    y = (rows.ph - rows.initial_ph).to_numpy(float)
    ids = rows.soil_id.to_numpy()
    if not np.isfinite(y).all() or len(np.unique(ids)) < 10:
        raise ValueError("Need finite gains and at least ten distinct soils.")
    dev, held = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(x, groups=ids)
    )
    splits = [(dev[i], dev[j]) for i, j in GroupKFold(5).split(dev, groups=ids[dev])]
    max_pls = min(50, x.shape[1], min(len(i) for i, _ in splits) - 1)

    def score(trial, train, test, fold=None):
        model, a, b = fit_fold(estimator(kind, trial, max_pls), x, y, train, test)
        pred = np.asarray(model.predict(b)).ravel()
        if explain is not None and fold is not None:
            explain(fold, model, a, b)
        return pred

    def objective(trial):
        return np.mean([root_mean_squared_error(y[j], score(trial, i, j)) for i, j in splits])

    search = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    search.optimize(objective, n_trials=trials)
    fixed = optuna.trial.FixedTrial(search.best_params)
    test = score(fixed, dev, held)
    oof = np.full_like(y, np.nan)
    for fold, (i, j) in enumerate(GroupKFold(10).split(x, groups=ids)):
        oof[j] = score(fixed, i, j, fold)
    out = rows.copy()
    out["dose"] = x.dose.to_numpy()
    out["prediction_b"] = oof
    mask = np.full_like(y, np.nan)
    mask[held] = test
    out["prediction_a"] = mask
    return search.best_params, {"A": metrics(y[held], test), "B": metrics(y, oof)}, out


if __name__ == "__main__":
    from demo import simulate

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    scans, rows = simulate(40)
    rng = np.random.default_rng(7)
    for name in CHEMISTRY[1:]:
        rows[name] = rows.soil_id.map(dict(zip(scans.index, rng.lognormal(size=len(scans)))))
    for signature, method in [
        ("chemical", "RF"),
        ("chemical", "XGBoost"),
        ("spectral", "PLSR"),
        ("spectral", "Cubist"),
        ("hybrid", "PLSR"),
        ("hybrid", "Cubist"),
    ]:
        params, scores, _ = study(scans, rows, signature, method, trials=1, step=100)
        print("Simulation", signature, method, params, scores)
