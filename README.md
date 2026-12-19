# Reconstructing soil titration curves

Two soils can have the same starting pH and respond very differently to lime. I trained a Cubist regression model to estimate the pH change at each addition of calcium hydroxide from the soil’s mid-infrared spectrum, initial pH and cumulative dose.

[Geoderma paper](https://doi.org/10.1016/j.geoderma.2025.117645) · [Model](titration.py) · [Spectral processing](spectra.py) · [Example](demo.py)

![Measured versus predicted changes in soil pH for two Cubist models](assets/cubist.png)

*Figure 6. Ten-fold cross-validation across 418 soils. The left panel uses spectra and dose. The right panel adds initial pH. Both panels show an RMSE of 0.18 pH units. On the separate 20% test set, the hybrid model achieved 0.17 pH units (Table 3).*

## Try it on simulated soils

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest
```

The script simulates 100 soils, reserves 20 whole curves for testing and writes `out/titration.png`. The laboratory records are confidential. The demo uses a coarser spectral grid and fixed settings, so its error describes only the simulation.

![Two simulated spectra, their derivatives and the resulting pH curves](assets/simulation.png)

*These two simulated soils start near pH 5.3. After 15 mL of titrant, their pH values are 6.38 and 7.09.*

## How the split works

Each soil has one spectrum and several titration readings. A random split by reading could put the same spectrum on both sides. [The split](titration.py) uses the soil ID as a group and excludes that ID from the model inputs.

| Input to `evaluate(scans, readings)` | Layout |
| --- | --- |
| `scans` | One mean spectrum per soil, indexed by soil ID. Columns are increasing, evenly spaced wavenumbers in cm⁻¹. |
| `readings` | One row per dose with `soil_id`, `initial_ph`, `volume_ml` and `ph`. Volume is cumulative. |

The code takes a Savitzky–Golay first derivative, standardizes each spectrum independently, then predicts pH gain. Adding the initial pH gives the reconstructed curve.

<details>
<summary>Individual curves from the paper</summary>

![Example response curves at three quartiles of prediction error](assets/curves.png)

*Figure 7. Representative cross-validated curves at the first, second and third quartiles of curve-level RMSE. Rows show chemical, spectral and hybrid models. The paper expresses dose as a calcium carbonate equivalent per hectare. The simulation above uses titrant volume.*

</details>

Figures 6 and 7 by Hamza Jouichat and Lotfi Khiari, [Geoderma 465, 117645](https://doi.org/10.1016/j.geoderma.2025.117645), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original figure files rendered as PNG.
