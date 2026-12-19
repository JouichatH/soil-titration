"""Run the hybrid titration model on simulated soils and draw two test curves."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

from spectra import resample, sg1_snv
from titration import evaluate


def simulate(n=100):
    rng = np.random.default_rng(7)
    soil = np.arange(n)
    initial = rng.uniform(4.4, 5.8, n)
    buffer = rng.uniform(0, 1, n)

    # A latent buffering variable affects both peak height and the pH response.
    wn = np.linspace(4000, 600, 501)
    peaks = np.array([3600, 3380, 2920, 1640, 1430, 1030, 800])
    widths = np.array([52, 160, 48, 75, 50, 95, 38])
    bands = np.exp(-0.5 * ((wn - peaks[:, None]) / widths[:, None]) ** 2)
    heights = rng.uniform(0.06, 0.18, (n, len(peaks)))
    heights[:, 1] = 0.1 + 0.5 * buffer
    heights[:, 5] = 0.65 - 0.4 * buffer
    raw = heights @ bands + rng.uniform(0.1, 0.3, (n, 1))
    raw += rng.normal(0, 0.004, raw.shape)
    grid = np.arange(700, 3901, 20)
    scans = pd.DataFrame(resample(wn, raw, grid), index=soil, columns=grid)

    volume = np.arange(3, 31, 3)
    gain = (7.6 - initial[:, None]) * (1 - np.exp(-volume / (8 + 16 * buffer[:, None])))
    ph = initial[:, None] + gain + rng.normal(0, 0.04, gain.shape)
    readings = pd.DataFrame(
        {
            "soil_id": np.repeat(soil, len(volume)),
            "initial_ph": np.repeat(initial, len(volume)),
            "volume_ml": np.tile(volume, n),
            "ph": ph.ravel(),
        }
    )
    return scans, readings


def plot(scans, test, path):
    # These simulated soils start near pH 5.3 but differ in buffering.
    sample = scans.loc[[0, 73]]
    grid = sample.columns.to_numpy()
    processed = sg1_snv(sample, grid)
    fig, (raw, sg, ph) = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for (soil, spectrum), row, color in zip(
        sample.iterrows(), processed, ["#006d77", "#c25421"]
    ):
        raw.plot(grid, spectrum, color=color, label=f"Soil {soil}")
        sg.plot(grid, row, color=color)
        curve = test[test["soil_id"] == soil].sort_values("volume_ml")
        ph.plot(curve.volume_ml, curve.predicted_ph, color=color)
        ph.scatter(curve.volume_ml, curve.ph, color=color, s=24, ec="white", zorder=3)

    raw.legend(frameon=False)
    raw.set_ylabel("Absorbance")
    sg.set_ylabel("Standardized derivative")
    for ax in (raw, sg):
        ax.set(xlim=(3950, 650), xlabel="Wavenumber (cm⁻¹)")
    ph.set(xlabel="Cumulative Ca(OH)₂ (mL)", ylabel="pH")
    ph.plot([], [], "o", color="#425163", label="Simulated")
    ph.plot([], [], "-", color="#425163", label="Predicted")
    ph.legend(frameon=False, loc="lower right", fontsize=9)
    for ax, label in zip(
        (raw, sg, ph), ("MIR spectra", "First derivative + SNV", "Held-out soils")
    ):
        ax.set_title(label, loc="left", weight="bold", pad=12)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    scans, readings = simulate()
    test = evaluate(scans, readings)
    error = root_mean_squared_error(test.ph, test.predicted_ph)
    print(f"Simulation | {test.soil_id.nunique()} test soils | RMSE {error:.3f} pH units")
    Path("out").mkdir(exist_ok=True)
    plot(scans, test, "out/titration.png")
