# Physics-guided 3D InSAR mapping of hillslope and channel sediment sources for debris-flow simulations in Peru

**[Open the executed notebook](Chosica.ipynb)** · [Watch the simulation](media/transport.mp4) · [Explore 750 contributing units](media/basin_explorer.zip) · [Download the print figures](figures/print_plates.zip)

A creeping slope can be visible to radar long before a storm. Loose sediment in a channel can remain quiet until runoff mobilizes it. How much difference does that second reservoir make?

We combine **Sentinel-1 and TerraSAR-X** observations with terrain and optical predictors across **163.34 km²** of the Rímac and Santa Eulalia drainage network in the Peruvian Andes. A physics-guided multilayer perceptron (PG-MLP) maps candidate sediment stores. Five controlled SynxFlow experiments test how their placement changes downstream storage.

![Mapped PG-MLP decisions and the smaller set of hillslope and channel patches supplied to the flow model](figures/F11_classification.png)

*Left, model decisions including uncertain terrain and radar gaps. Right, the persistent inventory used to initialize the combined scenario. Source eligibility and simulated motion are separate quantities.*

> **En español** · Abre [Chosica.ipynb](Chosica.ipynb) para ver el código, los mapas y las tablas ya calculados. Para explorar cada cuenca, descarga el [visor interactivo](media/basin_explorer.zip), descomprime el archivo y abre `basins.html`. Funciona sin conexión. El notebook reproduce las predicciones y analiza resultados guardados sin volver a correr SynxFlow.

## What changed when channel storage was included?

| Comparison | Result | Interpretation |
|---|---:|---|
| Five spatial folds, 23,772 reference cells | 96.66% overall agreement | The rules and models share predictors. This measures agreement with reference classes. |
| Hillslope average precision | 0.872 guided · 0.878 unguided · 0.599 radar withheld · 0.997 Extra Trees | The radar inputs helped recover these rules. The physical penalty did not improve discrimination. |
| Persistent source area | 98.28 ha hillslope · 431.64 ha channel | An assumed 0.50 m mean erodible bed and 0.40 porosity set the unscaled inventory. |
| Fixed supply, 15 minutes | 18.4 vs 1,918.3 m³ of receiving-strip gain | Low-motion channel storage produced **104.2×** the gain from hillslopes alone. Both cases begin with 294,840 m³ of solids. |
| Added supply, 90 minutes | 15,972 vs 129,476 m³ of peak mobile solids | The combined run starts with 5.39× the sediment. The contrast reflects both volume and placement. |
| Six field locations, 150 m windows | 5/6 any-cell matches · 3/6 mean matches | The direction of reported bed change is sensitive to the spatial criterion. |

## See the material move

The maps compare peak mobile solid-equivalent thickness, first recorded passage and final bulk bed change. Each maximum is taken over minute samples. The combined case received 30 minutes of effective rain followed by 60 minutes of drainage.

![Full-domain 90-minute simulation results in WGS 84 for hillslope and combined supply](figures/F13_rasters.png)

### Quirio and Pedregal

[Download the MP4](https://github.com/franzpsisco-blip/Physic-Guided-Learning---Debris-Flow/raw/refs/heads/main/media/transport.mp4) for all 91 recorded states. Four simulated minutes play per second. The snapshots below show solids in motion. The signed bed-change raster above shows where the bed ended higher or lower.

![Mobile solids in Quirio and Pedregal at 5, 15, 30 and 90 minutes](figures/R02_temporal.png)

## Which tributaries contribute most?

**Cashahuacra (C12), Pedregal (C32) and Quirio (C34)** account for **48.28%** of the combined scenario's bed loss. Quirio retained 55.89 ha of channel stock and no hillslope source. At La Ronda (C43), the model simulated passage but missed the documented filling within 150 m.

![Spatial distribution of bed loss and paired rankings by total and area-normalized contribution](figures/R06_contribucion.png)

*Bed loss means net removal from individual bed cells. Sediment can be stored again before reaching the river. A tributary's share of loss cannot establish its share of downstream discharge.*

## Run the analysis locally

Download the [complete repository](https://github.com/franzpsisco-blip/Physic-Guided-Learning---Debris-Flow/archive/refs/heads/main.zip) and extract it, or clone it with Git. From the repository root, use a fresh Python 3.10 or 3.11 environment.

**Windows PowerShell**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab Chosica.ipynb
```

**Linux or macOS**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab Chosica.ipynb
```

Choose **Run All Cells**. Set `UNIT = "C34"` to a different code for a local map and five-scenario table. Set `EXPORT = True` to write figures to `exports/` as PDF and 400 dpi PNG. The notebook reads both data files directly. Keep `results.zip` compressed for this workflow.

### Files

| File | Contents |
|---|---|
| [Chosica.ipynb](Chosica.ipynb) | Python analysis with embedded results, inference checks, map generation, unit lookup and the Quirio cross-section |
| [data/pgmlp_oof.npz](data/pgmlp_oof.npz) | Fold-specific standardized predictors, class references, group assignments, five trained networks, temperatures and benchmark predictions |
| [data/results.zip](data/results.zip) | Three GeoTIFFs, a GeoPackage, scenario time series, spatial diagnostics and local sensitivity tests. Includes `verify.py`, numerical checks and the two modified SynxFlow source files with GPLv3 license. |
| [media/basin_explorer.zip](media/basin_explorer.zip) | Standalone offline HTML viewer with a time slider, catchment map and sortable unit results |
| [media/transport.mp4](media/transport.mp4) | Combined-supply simulation, minutes 0–90 |
| [figures/print_plates.zip](figures/print_plates.zip) | Twelve PDF plates for drainage, classification, model performance, source sensitivity, cross-sections and unit comparisons |

For a quick audit without Jupyter, extract a separate copy of `data/results.zip` and run `python verify.py` from the extracted folder. This check uses only the Python standard library.

<details>
<summary><strong>Data dictionary and spatial conventions</strong></summary>

The display layers use longitude and latitude in WGS 84 (EPSG:4326). Each raster carries its own transform. Use the native 30 m budgets for areas and volumes. The 750 lateral units occupy 162.8901 km². Another 503 main-axis cells bring the connected domain to 163.3428 km². The 83,811 valid three-component observations cover 75.43 km².

**Chosica_90min_WGS84.tif**

| Band | Quantity |
|---|---|
| 1 | Decisions. 1 background, 2 hillslope, 3 channel, 4 receiver, 5 uncertain, 6 candidate hillslope in a radar gap |
| 2 | Valid ENU observation, 1 present and 0 absent |
| 3 | Prescribed stock, 0 none, 1 hillslope, 2 channel |
| 4 | Receiving strip, 1 inside and 0 outside |
| 5 | Numerical unit ID. Join to the `id` field of `resumen_90.csv`. Use `codigo` for human-readable unit codes. |
| 6 / 9 | Maximum sampled mobile equivalent thickness in mm, A / A + B |
| 7 / 10 | First minute with at least 1 mm of mobile solids, A / A + B |
| 8 / 11 | Final signed bulk bed change in mm, A / A + B |

**Other layers.** The band descriptions of `motion_score.tif` and `class_scores.tif` identify the radar evidence, class scores, normalized entropy and observation support. Read NoData from the raster metadata. The `balances` and `sectores` layers of `aporte_90.gpkg` locate contributing units and field sites.

**Tables.** `Oeste` denotes a 15-minute test, `Largo` a 90-minute run. `A` is hillslope supply, `BQ` is low-motion channel supply rescaled to match A, and `AB` combines the two unscaled inventories. In `aporte_*.csv`, `perdida_m3` is bed loss, `ganancia_m3` bed gain and `movil_m3` mobile stock in solid m³. `seccion_Quirio.csv` stores the transverse profile and 91 states.

</details>

## Scope and sources

The notebook replays the five archived networks and checks the resulting scores against the saved out-of-fold predictions. It does not retrain the networks, process raw SAR scenes or run the GPU solver. Repeating those upstream stages requires the original acquisitions, native input grids and the base solver. Standardized rows are specific to each held-out fold and should not be pooled as a training matrix.

Radar observations date from **2020**. The [INGEMMET field report A7459](https://sigrid.cenepred.gob.pe/sigridv3/documento/16933/descargar#page=156) documents affected locations in **March 2023**. These observations cannot identify sediment that remained stationary immediately before the storm. Scenarios support source comparisons, without establishing event probabilities or design loads.

- [Berardino et al. (2002) · Small baseline differential SAR interferograms](https://doi.org/10.1109/TGRS.2002.803792)
- [Roberts et al. (2017) · Spatial cross-validation](https://doi.org/10.1111/ecog.02881)
- [Xia and Ming (2025) · SynxFlow](https://doi.org/10.21105/joss.07586)

The [earlier three-script implementation](https://github.com/franzpsisco-blip/Physic-Guided-Learning---Debris-Flow/tree/98b62dc1d8869c41378d06504c0f19da45e4159c) remains in the Git history. Use the present notebook and its accompanying data for the results above.
