# Reconstructing soil titration curves

Two soils can have the same starting pH and respond very differently to lime. I used mid-infrared spectra to reconstruct how pH changes with each addition of calcium hydroxide.

[Reconstructing soil acidity neutralization curves using Machine learning and chemical or spectral soil signatures](https://doi.org/10.1016/j.geoderma.2025.117645) · Geoderma

[Methods](METHODS.md) · [Compare six models](study.py) · [Curve diagnostics and SHAP](interpret.py) · [Hybrid example](titration.py) · [Spectral processing](spectra.py) · [Animated preprocessing guide](https://github.com/JouichatH/soil-spectral-preprocessing) · [Example](demo.py)

## How I trained the model

For the hybrid model, I took the Savitzky–Golay first derivative of each spectrum and standardized it. Each training row paired that spectrum and the starting pH with a cumulative lime dose. Cubist learned to predict the change from the starting pH. I kept every reading from a soil in the same fold.

**Data and models.** The original training data and trained models are confidential. The [example](demo.py) fits a new model using public soil spectra and simulated titration readings.

![Measured versus predicted changes in soil pH for two Cubist models](assets/cubist.png)

*Figure 6. Ten-fold cross-validation across 418 soils. The left panel uses spectra and dose. The right panel adds initial pH. Both panels show an RMSE of 0.18 pH units. On the separate 20% test set, the hybrid model achieved 0.17 pH units (Table 3).*

## Try it with measured soil spectra

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest
```

The demo uses [100 measured MIR spectra](assets/mir.csv) from World Agroforestry (ICRAF) and ISRIC – World Soil Information via the [Open Soil Spectral Library v1.3](https://docs.soilspectroscopy.org/datasets/ICRAF_ISRIC.html) ([CC BY](https://creativecommons.org/licenses/by/4.0/)). The [sample selection](https://github.com/JouichatH/soil-spectral-preprocessing/tree/main/samples) keeps 650–3,950 cm⁻¹ in 2 cm⁻¹ steps. The demo filters each spectrum at full resolution, then keeps every tenth channel for Cubist.

The starting pH and titration responses are simulated. The example uses the difference in absorbance at 3,620 and 3,700 cm⁻¹ to vary the response across soils. It holds out 20 complete curves and writes `out/titration.png`.

![Two measured MIR spectra, their standardized derivatives and simulated titration curves](assets/simulation.png)

*The two simulated curves start near pH 5.17. After 15 mL of titrant, the simulated pH values are 6.35 and 6.98. The dots show the simulated readings and the lines show the predictions.*

## Compare models

`python study.py` runs the four algorithms across six combinations of model and inputs, with one trial per combination on a small simulated example. For the full search interface and optional explanations, see [the study protocol](METHODS.md). The figures from the paper use the original experiments.

## How the split works

Each soil has one spectrum and several titration readings. A random split by reading could put the same spectrum on both sides. [The split](titration.py) uses the soil ID as a group and excludes that ID from the model inputs.

| Input to `evaluate(scans, readings)` | Layout |
| --- | --- |
| `scans` | One mean spectrum per soil, indexed by soil ID. Columns are increasing, evenly spaced wavenumbers in cm⁻¹. |
| `readings` | One row per dose with `soil_id`, `initial_ph`, `volume_ml` and `ph`. Volume is cumulative. |

Adding the initial pH to each predicted gain gives the reconstructed curve.

<details>
<summary>Individual curves from the paper</summary>

![Example response curves at three quartiles of prediction error](assets/curves.png)

*Figure 7. Representative cross-validated curves at the first, second and third quartiles of curve-level RMSE. Rows show chemical, spectral and hybrid models. The paper expresses dose as a calcium carbonate equivalent per hectare. The simulation above uses titrant volume.*

</details>

Figures 6 and 7 by Hamza Jouichat and Lotfi Khiari, [Geoderma 465, 117645](https://doi.org/10.1016/j.geoderma.2025.117645), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Original figure files rendered as PNG.
