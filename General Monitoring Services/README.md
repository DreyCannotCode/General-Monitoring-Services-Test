# General Monitoring Services (Thesis)

This repository is a starting point for the thesis **"General Monitoring Services using XGB and BiLSTM"**.

## Goals

- Build a monitoring data pipeline that can ingest time series / event data.
- Train and evaluate models using:
  - **XGBoost (XGB)** for tabular/time-series feature-based modeling
  - **Bidirectional LSTM (BiLSTM)** for sequence modeling

## Structure

- `data/` — place raw and processed datasets here (do not commit sensitive data).
- `src/` — core Python modules for data loading, model definitions, training, and evaluation.
- `notebooks/` — exploratory analysis and experiments.
- `models/` — saved model artifacts.

## Getting started

1. Create a Python virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the dashboard locally:

```powershell
.\start_dashboard.ps1
```

This opens the dashboard at `http://127.0.0.1:8000/`.

4. Explore the notebook:

```bash
jupyter lab
```

5. Run training:

```powershell
.\train_model.ps1
```

Equivalent direct command:

```powershell
python -m src.train --data data/logs_labeled.csv --target will_fail_24h --task classification --epochs 5
```

For time-aware evaluation (recommended for forecasting/failure prediction), run:

```powershell
.\train_model.ps1 -SplitMethod time -TimeColumn timestamp
```

If your CSV is already ordered by time, omit `-TimeColumn` and it will split chronologically by row order.

## Notes

- This repo is a scaffold; you can adapt data loading and model definitions for your specific monitoring dataset.
- For sequence modeling, the BiLSTM expects a time-series shaped input (e.g., `(batch, timesteps, features)`).
