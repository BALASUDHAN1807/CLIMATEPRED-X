# CLIMATEPRED AI
An Explainable Machine Learning Framework for Urban Heat Prediction, Climate Trend Analysis and Climate Risk Intelligence

**21CEO310T – Global Warming and Climate Change · LLT / CLA-2 working model**
Team: G. Sai Santosh Preetam, Charles Issac, Deepshika, Balasudhan R, Y. Gopi — SRM IST, Kattankulathur

## Links
- 🌐 **Live app:** https://climatepred-ai.onrender.com (free tier — first load after idle takes ~1 min)
- 📓 **Colab notebook:** https://colab.research.google.com/drive/1W0NntVHDVVoxveGa4qT9vbZwPZe5ce0W?usp=sharing

## Contents
| Path | What it is |
|---|---|
| `ClimatePred_AI.ipynb` | Complete, **already executed** notebook (data → EDA → features → 6 regressors → metrics → heat-risk classifiers → SHAP → simulator → Gradio UI) |
| `app.py` | Web application (11 tabs: overview, live prediction, historical prediction and simulator, dataset explorer, EDA, model lab, evaluation, SHAP, simulator, climate science, documentation) — loads saved models, no training needed |
| `data/raw/*.csv` | Real NASA POWER daily data, 6 Tamil Nadu cities, 2015-01-01 → 2025-10-31 |
| `data/external/*.csv` | CO₂ (NOAA) and global temperature (NASA GISTEMP) series for the Climate Science tab |
| `data/processed/climatepred_features.csv` | Engineered modelling table |
| `models/` | Trained XGBoost regressor, Random Forest, heat-risk classifier, metadata |
| `reports/ClimatePred_AI_Technical_Report.pdf` | Technical report (also `.docx`) |
| `reports/model_comparison.csv`, `classification_comparison.csv` | Actual evaluation results |
| `reports/figures/` | All 15 figures |
| `live.py` | Live prediction from recent Open-Meteo observations, with NASA POWER as a backup (see below) |
| `tests/` | Tests for the live prediction: `python -m pytest` |
| `ghg.py` | Charts for the Climate Science tab. CH₄ and N₂O are read from NOAA when the app starts |
| `pipeline.py` | Same code as the notebook, as a plain script |

## Run the demo (no training)
```bash
pip install -r requirements.txt
python app.py            # opens http://127.0.0.1:7860
python app.py --share    # public link
```

## How the live prediction gets its data
1. **The visitor's browser asks Open-Meteo.** Open-Meteo limits requests per IP address, and a free host shares its address with many other apps, so asking from the server was often refused (HTTP 429).
2. **If the browser cannot, the server asks Open-Meteo** and keeps the answer for one hour.
3. **If that also fails, the server asks NASA POWER.** NASA publishes a few days late, so the page then says clearly that the result is not a forecast for tomorrow. NASA does not publish recent cloud cover, so it is estimated from sunshine, humidity, daily temperature range, season and place. On the test period this changes the mean error only from 1.002 °C to 1.004 °C.

## Re-run everything (optional, ~3 min)
Open `ClimatePred_AI.ipynb` in Colab / Jupyter and *Run all*. It downloads the data from NASA POWER if `data/raw/` is missing, so the whole pipeline is reproducible from scratch (seed 42).

## Key results (chronological test period Mar 2024 – Oct 2025)
| Model | MAE °C | MSE | RMSE °C | R² |
|---|---|---|---|---|
| Persistence baseline | 1.137 | 2.389 | 1.546 | 0.827 |
| Linear Regression | 1.064 | 1.919 | 1.385 | 0.861 |
| SVR (RBF) | 1.009 | 1.757 | 1.326 | 0.873 |
| Decision Tree | 1.078 | 2.002 | 1.415 | 0.855 |
| Random Forest | 1.014 | 1.773 | 1.332 | 0.872 |
| **XGBoost (tuned)** | **1.002** | **1.720** | **1.312** | **0.876** |

Heat-risk classification: XGBoost accuracy 0.949, ROC-AUC 0.980. Unseen-city test: beats persistence on all six held-out cities.

Data: NASA POWER Project (https://power.larc.nasa.gov/). Predictions are research outputs, not official forecasts.
