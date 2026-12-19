"""Predict pH change from a soil spectrum, starting pH and cumulative lime dose."""

import numpy as np
import pandas as pd
from cubist import Cubist
from sklearn.model_selection import GroupShuffleSplit

from spectra import sg1_snv


def split_soils(readings, seed=42):
    """Keep the whole titration curve together, including soils with more readings."""
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train, test = next(split.split(readings, groups=readings["soil_id"]))
    return readings.iloc[train], readings.iloc[test]


def evaluate(scans, readings, *, channel_step=1):
    """Return predictions for the held-out soils. Scan columns are wavenumbers."""
    if not scans.index.is_unique or scans.index.hasnans:
        raise ValueError("Expected one mean spectrum per soil ID.")
    if not readings["soil_id"].isin(scans.index).all():
        raise ValueError("A soil in the titration table has no spectrum.")
    if not np.isfinite(readings[["initial_ph", "volume_ml", "ph"]].to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite pH or volume.")
    if (readings["volume_ml"] < 0).any():
        raise ValueError("Cumulative volume cannot be negative.")
    if (readings.groupby("soil_id")["initial_ph"].nunique() != 1).any():
        raise ValueError("Starting pH must be constant within each soil.")

    # This transformation uses only the individual scan. No across-soil statistics.
    grid = scans.columns.to_numpy(dtype=float)
    spectra = pd.DataFrame(sg1_snv(scans, grid), index=scans.index, columns=grid).add_prefix(
        "mir_"
    )
    # Filter the full scan before thinning the predictors for the demo.
    spectra = spectra.iloc[:, ::channel_step]

    def features(rows):
        inputs = rows[["soil_id", "initial_ph", "volume_ml"]]
        return inputs.join(spectra, on="soil_id").drop(columns="soil_id")

    train, test = split_soils(readings)
    model = Cubist(n_committees=5, random_state=42)
    model.fit(features(train), train["ph"] - train["initial_ph"])
    delta = model.predict(features(test))
    return test.assign(predicted_ph=test["initial_ph"] + delta)
