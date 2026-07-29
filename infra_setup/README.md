# Infrastructure Setup

This folder contains the files used for dataset ingestion and profiling.

## Dataset source and version

Dataset: M5 Forecasting - Accuracy

Source: Kaggle competition dataset provided for the M5 Forecasting Accuracy
competition.

Download date: 06-07-2026

Files used:

- `calendar.csv`
- `sales_train_validation.csv`
- `sales_train_evaluation.csv`
- `sell_prices.csv`





## Dataset

This project uses the M5 Forecasting - Accuracy dataset obtained from Kaggle.

The dataset is used to develop and evaluate the data ingestion, preprocessing
and forecasting pipeline during this project.

The dataset is not included in this repository. Anyone using this project
should download the dataset from the original source and ensure their use
complies with the dataset's terms and conditions.

If this project is later adopted for production or commercial use, the dataset
should be reviewed and replaced with appropriately licensed production data if
required.

## Main file

```text
profile_data.py
```

This script:

- loads the M5 CSV files
- converts them to Parquet
- creates `schema.json`
- creates `eda_report.html`

## Run the script

From the project root:

```powershell
python infra_setup\profile_data.py
```

## Generated files

```text
data/processed/calendar.parquet
data/processed/sales_validation.parquet
data/processed/sales_evaluation.parquet
data/processed/sell_prices.parquet
infra_setup/schema.json
infra_setup/eda_report.html
```

## Docker environment

This project uses a CPU-based Python Docker image because the development computer does not have an NVIDIA GPU.

Build and run the container with:

```powershell
docker compose build
docker compose up
```
The Dockerfile and docker-compose.yml are kept at the repository root so Docker
commands can be run directly from the main project directory.