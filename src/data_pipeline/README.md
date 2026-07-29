# TimesFM Zero-Shot Forecasting

## Overview

This project uses the M5 retail sales dataset to build a zero-shot time-series forecasting system with TimesFM.

The project includes:

- data ingestion
- exploratory data analysis
- data preprocessing
- rolling-window generation
- TimesFM inference
- model evaluation
- Docker support

## Dataset

The project uses the M5 Forecasting dataset.

Place these files inside:

```text
data/raw/
```

Required files:

```text
calendar.csv
sales_train_validation.csv
sales_train_evaluation.csv
sell_prices.csv
```


## Install dependencies

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
pip install -r requirements.txt
```

## Generate Phase 1 outputs

Run:

```powershell
python infra_setup\profile_data.py
```

This creates:

- Parquet versions of the datasets
- `schema.json`
- `eda_report.html`

## Run the preprocessing pipeline

```powershell
python -m src.data_pipeline.preprocess
```

## Run the tests

```powershell
 python -m pytest -v  
```

## Run with Docker

Make sure Docker Desktop is running.

```powershell
docker compose build
docker compose up
```

## Current progress

Phase 1 includes:

- Docker environment
- M5 dataset ingestion
- exploratory data analysis
- Parquet conversion
- schema generation
- missing-value handling
- rolling-window generation
- unit tests