from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SCHEMA_PATH = PROJECT_ROOT / "infra_setup" / "schema.json"
REPORT_PATH = PROJECT_ROOT / "infra_setup" / "eda_report.html"


FILES = {
    "calendar": "calendar.csv",
    "sales_validation": "sales_train_validation.csv",
    "sales_evaluation": "sales_train_evaluation.csv",
    "sell_prices": "sell_prices.csv",
}


def load_datasets() -> dict[str, pd.DataFrame]:
    """Load all required M5 CSV files."""
    datasets: dict[str, pd.DataFrame] = {}

    for dataset_name, filename in FILES.items():
        path = RAW_DIR / filename

        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

        print(f"Loading {filename}...")
        datasets[dataset_name] = pd.read_csv(path)

    return datasets


def convert_to_parquet(datasets: dict[str, pd.DataFrame]) -> None:
    """Save each raw dataset in compressed Parquet format."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for name, dataframe in datasets.items():
        output_path = PROCESSED_DIR / f"{name}.parquet"

        print(f"Writing {output_path.name}...")
        dataframe.to_parquet(
            output_path,
            index=False,
            compression="snappy",
        )


def column_profile(dataframe: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate a serialisable profile for every column."""
    profile: list[dict[str, Any]] = []

    for column in dataframe.columns:
        series = dataframe[column]

        column_data: dict[str, Any] = {
            "name": column,
            "dtype": str(series.dtype),
            "nullable": bool(series.isna().any()),
            "null_count": int(series.isna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
        }

        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()

            column_data["minimum"] = (
                float(non_null.min()) if not non_null.empty else None
            )
            column_data["maximum"] = (
                float(non_null.max()) if not non_null.empty else None
            )

        profile.append(column_data)

    return profile


def build_schema(datasets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Build a strict JSON-compatible data contract."""
    schema: dict[str, Any] = {
        "schema_version": "1.0.0",
        "dataset": "M5 Forecasting Accuracy",
        "description": (
            "Data contract for the M5 retail time-series forecasting dataset."
        ),
        "tables": {},
    }

    for name, dataframe in datasets.items():
        schema["tables"][name] = {
            "row_count": int(len(dataframe)),
            "column_count": int(len(dataframe.columns)),
            "columns": column_profile(dataframe),
        }

    schema["constraints"] = {
        "sales": {
            "identifier_columns": [
                "id",
                "item_id",
                "dept_id",
                "cat_id",
                "store_id",
                "state_id",
            ],
            "day_column_prefix": "d_",
            "sales_minimum": 0,
            "sales_must_be_numeric": True,
        },
        "calendar": {
            "required_columns": [
                "date",
                "wm_yr_wk",
                "weekday",
                "wday",
                "month",
                "year",
                "d",
            ],
            "date_format": "YYYY-MM-DD",
            "day_identifier_pattern": "^d_[0-9]+$",
        },
        "sell_prices": {
            "required_columns": [
                "store_id",
                "item_id",
                "wm_yr_wk",
                "sell_price",
            ],
            "sell_price_minimum": 0,
        },
    }

    return schema


def save_schema(schema: dict[str, Any]) -> None:
    """Save the generated schema as valid formatted JSON."""
    with SCHEMA_PATH.open("w", encoding="utf-8") as file:
        json.dump(schema, file, indent=2)


def build_html_report(datasets: dict[str, pd.DataFrame]) -> None:
    """Create a lightweight HTML profiling report."""
    sections: list[str] = [
        "<html>",
        "<head>",
        "<meta charset='utf-8'>",
        "<title>M5 Data Profiling Report</title>",
        "<style>",
        "body { font-family: Arial, sans-serif; margin: 40px; }",
        "table { border-collapse: collapse; width: 100%; margin-bottom: 30px; }",
        "th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }",
        "th { background: #f2f2f2; }",
        "</style>",
        "</head>",
        "<body>",
        "<h1>M5 Forecasting Data Profiling Report</h1>",
    ]

    for name, dataframe in datasets.items():
        missing = dataframe.isna().sum()

        summary = pd.DataFrame(
            {
                "column": dataframe.columns,
                "dtype": dataframe.dtypes.astype(str).values,
                "null_count": missing.values,
                "unique_count": [
                    dataframe[column].nunique(dropna=True)
                    for column in dataframe.columns
                ],
            }
        )

        sections.append(f"<h2>{name}</h2>")
        sections.append(
            f"<p>Rows: {len(dataframe):,} | "
            f"Columns: {len(dataframe.columns):,}</p>"
        )
        sections.append(summary.to_html(index=False))

    calendar = datasets["calendar"].copy()
    calendar["date"] = pd.to_datetime(calendar["date"], errors="coerce")

    sections.append("<h2>Timestamp range</h2>")
    sections.append(
        f"<p>{calendar['date'].min()} to {calendar['date'].max()}</p>"
    )

    sales = datasets["sales_evaluation"]
    entity_summary = pd.DataFrame(
        {
            "entity": [
                "Series",
                "Items",
                "Departments",
                "Categories",
                "Stores",
                "States",
            ],
            "unique_count": [
                sales["id"].nunique(),
                sales["item_id"].nunique(),
                sales["dept_id"].nunique(),
                sales["cat_id"].nunique(),
                sales["store_id"].nunique(),
                sales["state_id"].nunique(),
            ],
        }
    )

    sections.append("<h2>Entity summary</h2>")
    sections.append(entity_summary.to_html(index=False))
    sections.extend(["</body>", "</html>"])

    REPORT_PATH.write_text("\n".join(sections), encoding="utf-8")


def main() -> None:
    datasets = load_datasets()

    convert_to_parquet(datasets)

    schema = build_schema(datasets)
    save_schema(schema)

    build_html_report(datasets)

    print("\nPhase 1 ingestion outputs created:")
    print(f"- Parquet files: {PROCESSED_DIR}")
    print(f"- Schema: {SCHEMA_PATH}")
    print(f"- HTML report: {REPORT_PATH}")


if __name__ == "__main__":
    main()