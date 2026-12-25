# EV Battery Intelligence

**Live demo:** [https://your-app-name.streamlit.app](https://pulkitgupta51734-ev-battery-intelligence-appdashboard-x5quku.streamlit.app)

Predicting State of Health (SOH) and Remaining Useful Life (RUL) of lithium-ion cells, with an interactive Streamlit dashboard.

![SOH monitoring](screenshots/monitor_soh.png)

![RUL monitoring](screenshots/monitor_rul.png)

![Degradation signals](screenshots/degradation_signals.png)




## Results
Measured on 25 cells that were never used in training.

| Task | Model (chosen by cross-validation) | MAE | RMSE | R² |
|---|---|---|---|---|
| SOH | Random Forest | 0.857 points | 1.377 points | 0.917 |
| RUL | XGBoost | 69.0 cycles | 109.7 cycles | 0.872 |

| Model | SOH MAE | SOH R² | RUL MAE | RUL R² |
|---|---|---|---|---|
| Baseline (mean) | 3.604 | -0.001 | 258.8 | -0.047 |
| Linear Regression | 1.849 | 0.485 | 141.0 | 0.649 |
| Random Forest | 0.857 | 0.917 | 53.4 | 0.895 |
| XGBoost | 0.899 | 0.905 | 69.0 | 0.872 |

Random Forest scored better on the RUL test cells, but XGBoost had the lower cross-validation RMSE (147.3 vs 150.2). The test set was not used to choose models.

![Model comparison](screenshots/model_comparison.png)
![RUL model comparison](screenshots/model_comparison_rul.png)


## Dataset
MIT-Stanford-Toyota fast-charging dataset: 124 commercial LFP/graphite cells (1.1 Ah). Download the three `batchdata` .mat files from https://data.matr.io/1/ into `data/raw/`. Raw data is not included in this repository.

Severson, K. A. et al. "Data-driven prediction of battery cycle life before capacity degradation." Nature Energy 4, 383-391 (2019).

## Methodology
- **Cleaning:** follows the authors' cell exclusions and merges.
- **Split:** by cell (99 train, 25 test), stratified by batch, seed 42.
- **Validation:** 5-fold grouped cross-validation on training cells.
- **Training rows:** every 5th cycle. Testing uses every cycle from cycle 10.
- **Features:** resistance, temperature and charge time, smoothed over past cycles and compared with cycle 10.
- **RUL only:** past capacity trend and changes in the discharge voltage curve. The SOH model receives no capacity information.

## Engineering background
**Degradation.** Cells lose capacity mainly as usable lithium is consumed, for example by growth of the solid electrolyte interphase (SEI) on the graphite anode. Fast charging can also cause lithium plating. Loss of active material and rising resistance add to ageing.

**Cycles and capacity.** In this data, capacity fades slowly and then drops faster after a "knee point". Cycle life ranges from 148 to 2,237 cycles, so cycle count alone does not determine health.

**Definitions.**
- SOH (%) = discharge capacity / 1.1 Ah × 100
- End of life = 80% SOH (0.88 Ah)
- RUL = end-of-life cycle - current cycle

**Models.** Linear Regression fits a weighted sum of the inputs. Random Forest averages many decision trees built on random samples. XGBoost adds trees one at a time, each correcting the errors left by the earlier ones.

**BMS applications.** Health estimates of this kind could support maintenance planning, warranty assessment, charging-limit decisions and second-life screening.

## What the models rely on
![Feature importance](reports/figures/feature_importance.png)

- **SOH:** mainly change in charge time, cycle count and change in resistance. Charge time depends on the fixed charging protocol, so this may not transfer to real driving.
- **RUL:** mainly changes in the discharge voltage curve and the capacity trend. These need controlled, comparable discharge cycles.

Importance was measured by permutation on the test cells and was not used to select features.

## Installation (macOS)
```bash
brew install python@3.13 libomp
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python -m src.data_preprocessing
python -m src.eda
python -m src.features
python -m src.train
python -m pytest
streamlit run app/dashboard.py
```

## Limitations
- LFP cells under laboratory fast charging. Not validated for NMC cells, packs or real driving.
- Results come from a single train/test split.
- The same charging protocol can appear in both training and test cells.
- RUL tends to be less accurate early in a cell's life.
- CSV upload expects the engineered features, not raw sensor logs.
