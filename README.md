# TimesFM Zero-Shot Forecasting

## Project overview

This project develops an end-to-end zero-shot time-series forecasting system
using Google's TimesFM foundation model.

The selected use case is retail demand forecasting using the M5 Forecasting
dataset.

The project focuses on the engineering required around a pretrained forecasting
model, including:

- reproducible containerised environments;
- large-scale data ingestion;
- schema enforcement;
- time-series preprocessing;
- causal missing-value handling;
- rolling-window generation;
- zero-shot model inference;
- baseline comparisons;
- evaluation;
- API deployment.

## Current status

Phase 1 is complete.

Completed Phase 1 components include:

- Docker and Docker Compose environment;
- M5 dataset ingestion;
- CSV-to-Parquet conversion;
- exploratory data analysis;
- generated data schema;
- generated HTML profiling report;
- causal missing-value pipeline;
- vectorised rolling-window generation;
- bidirectional series-ID routing;
- automated pipeline tests.

## Dataset

This project uses the M5 Forecasting dataset.

The dataset contains daily retail sales for thousands of product-store
combinations and includes:

- historical sales;
- product hierarchy;
- store and state identifiers;
- calendar information;
- events;
- SNAP indicators;
- weekly selling prices.

Raw dataset files should be placed in:

```text
data/raw/
```

Expected files:

```text
calendar.csv
sales_train_validation.csv
sales_train_evaluation.csv
sell_prices.csv
```

Dataset files are excluded from version control.


## Local setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Generate Phase 1 data outputs

Run:

```bash
python infra_setup/profile_data.py
```

This creates:

```text
data/processed/calendar.parquet
data/processed/sales_validation.parquet
data/processed/sales_evaluation.parquet
data/processed/sell_prices.parquet
infra_setup/schema.json
infra_setup/eda_report.html
```

## Run the preprocessing pipeline

```bash
python -m src.data_pipeline.preprocess
```

Expected output includes:

```text
Contexts shape: (batch_size, 512, 1)
Targets shape: (batch_size, 28)
```

## Run tests

```bash
pytest -v
```

## Run with Docker

Ensure Docker Desktop is running.

Build the image:

```bash
docker compose build
```

Run the Phase 1 validation tests:

```bash
docker compose up
```

## Phase 1 validation

Phase 1 validates that:

- raw data can be ingested successfully;
- Parquet outputs are created;
- the generated schema is valid JSON;
- entity identifiers and timestamp ranges are profiled;
- missing values are handled without future information;
- rolling windows use past context only;
- context tensors follow `[batch, context, 1]`;
- product-series mappings are reversible;
- tests pass locally and inside Docker.

## Next phase

The next phase will integrate TimesFM for zero-shot inference.

Planned work includes:

- loading pretrained TimesFM weights;
- CPU-compatible device selection;
- generating 28-day sales forecasts;
- mapping predictions back to dates and product IDs;
- recording inference latency;
- producing point and quantile forecasts.