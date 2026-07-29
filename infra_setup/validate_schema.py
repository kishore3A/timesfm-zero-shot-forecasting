from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = PROJECT_ROOT / "infra_setup" / "schema.json"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


PARQUET_FILES = {
    "calendar": PROCESSED_DIR / "calendar.parquet",
    "sales_validation": PROCESSED_DIR / "sales_validation.parquet",
    "sales_evaluation": PROCESSED_DIR / "sales_evaluation.parquet",
    "sell_prices": PROCESSED_DIR / "sell_prices.parquet",
}


def load_schema() -> dict:
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Schema not found: {SCHEMA_PATH}")

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_required_columns(
    dataframe: pd.DataFrame,
    required_columns: list[str],
    table_name: str,
) -> None:
    missing = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"{table_name} is missing required columns: {missing}"
        )


def validate_calendar(dataframe: pd.DataFrame, schema: dict) -> None:
    rules = schema["constraints"]["calendar"]

    validate_required_columns(
        dataframe,
        rules["required_columns"],
        "calendar",
    )

    parsed_dates = pd.to_datetime(dataframe["date"], errors="coerce")

    if parsed_dates.isna().any():
        raise ValueError("calendar contains invalid dates.")

    pattern = re.compile(rules["day_identifier_pattern"])

    invalid_day_ids = dataframe.loc[
        ~dataframe["d"].astype(str).str.match(pattern),
        "d",
    ]

    if not invalid_day_ids.empty:
        raise ValueError(
            f"calendar contains invalid day IDs: "
            f"{invalid_day_ids.head().tolist()}"
        )


def validate_sales(dataframe: pd.DataFrame, schema: dict) -> None:
    rules = schema["constraints"]["sales"]

    validate_required_columns(
        dataframe,
        rules["identifier_columns"],
        "sales",
    )

    day_columns = [
        column
        for column in dataframe.columns
        if column.startswith(rules["day_column_prefix"])
    ]

    if not day_columns:
        raise ValueError("No daily sales columns were found.")

    sales_values = dataframe[day_columns]

    non_numeric_columns = [
        column
        for column in day_columns
        if not pd.api.types.is_numeric_dtype(sales_values[column])
    ]

    if non_numeric_columns:
        raise TypeError(
            f"Non-numeric sales columns found: {non_numeric_columns[:10]}"
        )

    minimum_allowed = rules["sales_minimum"]

    if (sales_values < minimum_allowed).any().any():
        raise ValueError(
            f"Sales values must be at least {minimum_allowed}."
        )

    if dataframe["id"].duplicated().any():
        raise ValueError("Sales series IDs must be unique.")


def validate_prices(dataframe: pd.DataFrame, schema: dict) -> None:
    rules = schema["constraints"]["sell_prices"]

    validate_required_columns(
        dataframe,
        rules["required_columns"],
        "sell_prices",
    )

    if dataframe["sell_price"].isna().any():
        raise ValueError("sell_prices contains missing price values.")

    minimum_allowed = rules["sell_price_minimum"]

    if (dataframe["sell_price"] < minimum_allowed).any():
        raise ValueError(
            f"Sell prices must be at least {minimum_allowed}."
        )


def main() -> None:
    schema = load_schema()

    datasets = {}

    for name, path in PARQUET_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Required Parquet file missing: {path}")

        datasets[name] = pd.read_parquet(path)

    validate_calendar(datasets["calendar"], schema)
    validate_sales(datasets["sales_validation"], schema)
    validate_sales(datasets["sales_evaluation"], schema)
    validate_prices(datasets["sell_prices"], schema)

    print("Schema enforcement passed for all M5 datasets.")


if __name__ == "__main__":
    main()