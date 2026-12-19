"""Predict simulated pH changes from measured ICRAF–ISRIC spectra."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

from spectra import sg1_snv
from titration import evaluate


def simulate(n=100):
    scans = pd.read_csv(
        Path(__file__).parent / "assets" / "mir.csv", index_col="soil_id", nrows=n
    )
    scans.columns = scans.columns.astype(int)
    rng = np.random.default_rng(17)
    initial = rng.uniform(4.4, 5.8, len(scans))

    # This artificial relationship is only for the example.
    contrast = (scans[3620] - scans[3700]).to_numpy()
    buffer = 1 / (1 + np.exp(-6 * (contrast - 0.3)))
    volume = np.arange(3, 31, 3)
    gain = (7.6 - initial[:, None]) * (1 - np.exp(-volume / (8 + 16 * buffer[:, None])))
    ph = initial[:, None] + gain + rng.normal(0, 0.04, gain.shape)
    readings = pd.DataFrame(
        {
            "soil_id": np.repeat(scans.index, len(volume)),
            "initial_ph": np.repeat(initial, len(volume)),
            "volume_ml": np.tile(volume, len(scans)),
            "ph": ph.ravel(),
        }
    )
    return scans, readings


def plot(scans, test, path):
    # The two simulated curves start at nearly the same pH.
    sample = scans.loc[["FS15R_FS4990", "FS15R_FS4132"]]
    grid = sample.columns.to_numpy()
    processed = sg1_snv(sample, grid)
    fig, (raw, sg, ph) = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for (soil, spectrum), row, color in zip(
        sample.iterrows(), processed, ["#006d77", "#c25421"]
    ):
        raw.plot(grid, spectrum, color=color, label=soil)
        sg.plot(grid, row, color=color)
        curve = test[test["soil_id"] == soil].sort_values("volume_ml")
        ph.plot(curve.volume_ml, curve.predicted_ph, color=color)
        ph.scatter(curve.volume_ml, curve.ph, color=color, s=24, ec="white", zorder=3)

    raw.legend(frameon=False, fontsize=9)
    raw.set_ylabel("Absorbance")
    sg.set_ylabel("Standardized derivative")
    for ax in (raw, sg):
        ax.set(xlim=(3950, 650), xlabel="Wavenumber (cm⁻¹)")
    ph.set(xlabel="Cumulative Ca(OH)₂ (mL)", ylabel="pH")
    ph.plot([], [], "o", color="#425163", label="Simulated")
    ph.plot([], [], "-", color="#425163", label="Predicted")
    ph.legend(frameon=False, loc="lower right", fontsize=9)
    for ax, label in zip(
        (raw, sg, ph),
        ("Measured MIR spectra", "First derivative + SNV", "Simulated titrations"),
    ):
        ax.set_title(label, loc="left", weight="bold", pad=12)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    scans, readings = simulate()
    test = evaluate(scans, readings, channel_step=10)
    error = root_mean_squared_error(test.ph, test.predicted_ph)
    print(f"Simulation | {test.soil_id.nunique()} test soils | RMSE {error:.3f} pH units")
    Path("out").mkdir(exist_ok=True)
    plot(scans, test, "out/titration.png")
