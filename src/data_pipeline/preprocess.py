from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view


IDENTIFIER_COLUMNS = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
]


@dataclass(frozen=True)
class WindowBatch:
    """Container for generated forecasting windows."""

    contexts: torch.Tensor
    targets: torch.Tensor
    series_ids: list[str]
    series_to_index: dict[str, int]
    index_to_series: dict[int, str]


def load_sales_parquet(path: str | Path) -> pd.DataFrame:
    """Load a processed M5 sales Parquet file."""
    parquet_path = Path(path)

    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    dataframe = pd.read_parquet(parquet_path)

    missing_columns = [
        column
        for column in IDENTIFIER_COLUMNS
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required identifier columns: {missing_columns}"
        )

    return dataframe


def get_day_columns(dataframe: pd.DataFrame) -> list[str]:
    """Return day columns sorted numerically: d_1, d_2, ..., d_n."""
    day_columns = [
        column for column in dataframe.columns if column.startswith("d_")
    ]

    if not day_columns:
        raise ValueError("No day columns beginning with 'd_' were found.")

    return sorted(
        day_columns,
        key=lambda column: int(column.split("_")[1]),
    )


def validate_sales_values(values: np.ndarray) -> None:
    """Validate that sales values are numeric and non-negative."""
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("Sales values must be numeric.")

    non_missing = values[~np.isnan(values)]

    if np.any(non_missing < 0):
        raise ValueError("Sales values cannot be negative.")


def causal_impute(values: np.ndarray) -> np.ndarray:
    """
    Fill missing values without using future observations.

    Each row represents one time series. Forward filling uses only earlier
    observations. Remaining leading gaps are filled with zero.
    """
    frame = pd.DataFrame(values)

    imputed = frame.ffill(axis=1).fillna(0.0)

    return imputed.to_numpy(dtype=np.float32)


def create_series_routes(
    series_ids: Sequence[str],
) -> tuple[dict[str, int], dict[int, str]]:
    """Create bidirectional mappings between IDs and tensor indices."""
    ids = [str(series_id) for series_id in series_ids]

    if len(ids) != len(set(ids)):
        raise ValueError("Series identifiers must be unique.")

    series_to_index = {
        series_id: index for index, series_id in enumerate(ids)
    }

    index_to_series = {
        index: series_id for series_id, index in series_to_index.items()
    }

    return series_to_index, index_to_series


def generate_windows(
    values: np.ndarray,
    context_length: int,
    horizon: int,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate vectorised context and target windows.

    Input:
        values shape: [number_of_series, number_of_timesteps]

    Output:
        contexts shape: [batch, context_length, 1]
        targets shape: [batch, horizon]
    """
    if values.ndim != 2:
        raise ValueError(
            "Values must have shape [number_of_series, timesteps]."
        )

    if context_length <= 0:
        raise ValueError("context_length must be positive.")

    if horizon <= 0:
        raise ValueError("horizon must be positive.")

    if stride <= 0:
        raise ValueError("stride must be positive.")

    total_window_length = context_length + horizon

    if values.shape[1] < total_window_length:
        raise ValueError(
            "Not enough timestamps for the requested context and horizon."
        )

    windows = sliding_window_view(
        values,
        window_shape=total_window_length,
        axis=1,
    )

    windows = windows[:, ::stride, :]

    contexts = windows[:, :, :context_length]
    targets = windows[:, :, context_length:]

    contexts = contexts.reshape(-1, context_length, 1)
    targets = targets.reshape(-1, horizon)

    return (
        contexts.astype(np.float32),
        targets.astype(np.float32),
    )


def build_window_batch(
    dataframe: pd.DataFrame,
    context_length: int,
    horizon: int,
    stride: int = 1,
    max_series: int | None = None,
) -> WindowBatch:
    """Convert an M5 sales DataFrame into TimesFM-style input windows."""
    working_data = dataframe

    if max_series is not None:
        if max_series <= 0:
            raise ValueError("max_series must be positive.")

        working_data = dataframe.head(max_series).copy()

    day_columns = get_day_columns(working_data)

    values = working_data[day_columns].to_numpy(dtype=np.float32)
    validate_sales_values(values)

    values = causal_impute(values)

    series_ids = working_data["id"].astype(str).tolist()
    series_to_index, index_to_series = create_series_routes(series_ids)

    context_array, target_array = generate_windows(
        values=values,
        context_length=context_length,
        horizon=horizon,
        stride=stride,
    )

    number_of_windows_per_series = (
        (values.shape[1] - context_length - horizon) // stride
    ) + 1

    expanded_series_ids = np.repeat(
        np.asarray(series_ids),
        number_of_windows_per_series,
    ).tolist()

    return WindowBatch(
        contexts=torch.from_numpy(context_array),
        targets=torch.from_numpy(target_array),
        series_ids=expanded_series_ids,
        series_to_index=series_to_index,
        index_to_series=index_to_series,
    )


def chronological_split(
    values: np.ndarray,
    validation_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split time series chronologically without shuffling.

    All training values occur before every validation value.
    """
    if values.ndim != 2:
        raise ValueError("Values must be a two-dimensional array.")

    if validation_size <= 0:
        raise ValueError("validation_size must be positive.")

    if validation_size >= values.shape[1]:
        raise ValueError(
            "validation_size must be smaller than the series length."
        )

    train = values[:, :-validation_size]
    validation = values[:, -validation_size:]

    return train, validation

def pad_sequences(
    sequences: Sequence[np.ndarray],
    target_length: int | None = None,
    padding_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pad variable-length one-dimensional sequences.

    Padding is added to the beginning so that the most recent observations
    remain aligned at the end of every sequence.

    Returns:
        padded_values: [number_of_series, target_length]
        padding_mask: [number_of_series, target_length]

    In the mask:
        1 means a real observation.
        0 means padding.
    """
    if not sequences:
        raise ValueError("At least one sequence is required.")

    normalised_sequences: list[np.ndarray] = []

    for sequence in sequences:
        array = np.asarray(sequence, dtype=np.float32)

        if array.ndim != 1:
            raise ValueError("Each sequence must be one-dimensional.")

        if len(array) == 0:
            raise ValueError("Sequences cannot be empty.")

        normalised_sequences.append(array)

    if target_length is None:
        target_length = max(len(sequence) for sequence in normalised_sequences)

    if target_length <= 0:
        raise ValueError("target_length must be positive.")

    padded = np.full(
        (len(normalised_sequences), target_length),
        padding_value,
        dtype=np.float32,
    )

    padding_mask = np.zeros(
        (len(normalised_sequences), target_length),
        dtype=np.int8,
    )

    for index, sequence in enumerate(normalised_sequences):
        trimmed_sequence = sequence[-target_length:]
        sequence_length = len(trimmed_sequence)

        padded[index, -sequence_length:] = trimmed_sequence
        padding_mask[index, -sequence_length:] = 1

    return padded, padding_mask

def main() -> None:
    project_root = Path(__file__).resolve().parents[2]

    parquet_path = (
        project_root
        / "data"
        / "processed"
        / "sales_evaluation.parquet"
    )

    sales = load_sales_parquet(parquet_path)

    batch = build_window_batch(
        dataframe=sales,
        context_length=512,
        horizon=28,
        stride=28,
        max_series=100,
    )

    print("Contexts shape:", tuple(batch.contexts.shape))
    print("Targets shape:", tuple(batch.targets.shape))
    print("Tracked windows:", len(batch.series_ids))
    print("Original series:", len(batch.series_to_index))


if __name__ == "__main__":
    main()