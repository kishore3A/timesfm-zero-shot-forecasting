import numpy as np
import pandas as pd
import pytest
import torch

from pathlib import Path

from src.data_pipeline.preprocess import (
    build_window_batch,
    causal_impute,
    chronological_split,
    create_series_routes,
    generate_windows,
    pad_sequences,
)


def test_causal_imputation_does_not_use_future_value():
    values = np.array(
        [[1.0, np.nan, np.nan, 8.0]],
        dtype=np.float32,
    )

    result = causal_impute(values)

    expected = np.array(
        [[1.0, 1.0, 1.0, 8.0]],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(result, expected)


def test_leading_missing_values_are_filled_with_zero():
    values = np.array(
        [[np.nan, np.nan, 3.0, 4.0]],
        dtype=np.float32,
    )

    result = causal_impute(values)

    expected = np.array(
        [[0.0, 0.0, 3.0, 4.0]],
        dtype=np.float32,
    )

    np.testing.assert_array_equal(result, expected)


def test_window_tensor_shape():
    values = np.array(
        [
            [1, 2, 3, 4, 5, 6],
            [10, 20, 30, 40, 50, 60],
        ],
        dtype=np.float32,
    )

    contexts, targets = generate_windows(
        values=values,
        context_length=3,
        horizon=2,
    )

    assert contexts.shape == (4, 3, 1)
    assert targets.shape == (4, 2)


def test_first_window_contains_only_past_context():
    values = np.array(
        [[1, 2, 3, 4, 5]],
        dtype=np.float32,
    )

    contexts, targets = generate_windows(
        values=values,
        context_length=3,
        horizon=2,
    )

    np.testing.assert_array_equal(
        contexts[0, :, 0],
        np.array([1, 2, 3], dtype=np.float32),
    )

    np.testing.assert_array_equal(
        targets[0],
        np.array([4, 5], dtype=np.float32),
    )


def test_chronological_split_preserves_time_order():
    values = np.array(
        [[1, 2, 3, 4, 5, 6]],
        dtype=np.float32,
    )

    train, validation = chronological_split(
        values,
        validation_size=2,
    )

    np.testing.assert_array_equal(
        train,
        np.array([[1, 2, 3, 4]], dtype=np.float32),
    )

    np.testing.assert_array_equal(
        validation,
        np.array([[5, 6]], dtype=np.float32),
    )

    assert train[0, -1] < validation[0, 0]


def test_bidirectional_series_routing():
    series_ids = ["series_a", "series_b", "series_c"]

    forward, backward = create_series_routes(series_ids)

    for series_id, index in forward.items():
        assert backward[index] == series_id


def test_duplicate_series_ids_are_rejected():
    with pytest.raises(ValueError):
        create_series_routes(["series_a", "series_a"])


def test_build_window_batch_returns_torch_tensors():
    dataframe = pd.DataFrame(
        {
            "id": ["A", "B"],
            "item_id": ["item_1", "item_2"],
            "dept_id": ["dept", "dept"],
            "cat_id": ["cat", "cat"],
            "store_id": ["store", "store"],
            "state_id": ["state", "state"],
            "d_1": [1, 10],
            "d_2": [2, 20],
            "d_3": [3, 30],
            "d_4": [4, 40],
            "d_5": [5, 50],
            "d_6": [6, 60],
        }
    )

    batch = build_window_batch(
        dataframe=dataframe,
        context_length=3,
        horizon=2,
    )

    assert isinstance(batch.contexts, torch.Tensor)
    assert isinstance(batch.targets, torch.Tensor)
    assert batch.contexts.shape == (4, 3, 1)
    assert batch.targets.shape == (4, 2)


def test_variable_length_sequences_are_left_padded():
    sequences = [
        np.array([1, 2, 3], dtype=np.float32),
        np.array([10, 20, 30, 40, 50], dtype=np.float32),
    ]

    padded, mask = pad_sequences(sequences)

    expected_padded = np.array(
        [
            [0, 0, 1, 2, 3],
            [10, 20, 30, 40, 50],
        ],
        dtype=np.float32,
    )

    expected_mask = np.array(
        [
            [0, 0, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ],
        dtype=np.int8,
    )

    np.testing.assert_array_equal(padded, expected_padded)
    np.testing.assert_array_equal(mask, expected_mask)


def test_padding_truncates_oldest_values():
    sequences = [
        np.array([1, 2, 3, 4, 5], dtype=np.float32),
    ]

    padded, mask = pad_sequences(
        sequences,
        target_length=3,
    )

    np.testing.assert_array_equal(
        padded,
        np.array([[3, 4, 5]], dtype=np.float32),
    )

    np.testing.assert_array_equal(
        mask,
        np.array([[1, 1, 1]], dtype=np.int8),
    )


def test_window_metadata_remains_aligned():
    dataframe = pd.DataFrame(
        {
            "id": ["series_A", "series_B"],
            "item_id": ["item_A", "item_B"],
            "dept_id": ["dept", "dept"],
            "cat_id": ["cat", "cat"],
            "store_id": ["store", "store"],
            "state_id": ["state", "state"],
            "d_1": [1, 10],
            "d_2": [2, 20],
            "d_3": [3, 30],
            "d_4": [4, 40],
            "d_5": [5, 50],
            "d_6": [6, 60],
        }
    )

    batch = build_window_batch(
        dataframe=dataframe,
        context_length=3,
        horizon=2,
    )

    assert batch.series_ids == [
        "series_A",
        "series_A",
        "series_B",
        "series_B",
    ]

    assert batch.index_to_series[
        batch.series_to_index["series_A"]
    ] == "series_A"

    assert batch.index_to_series[
        batch.series_to_index["series_B"]
    ] == "series_B"


def test_real_m5_subset_can_build_windows():
    project_root = Path(__file__).resolve().parents[1]
    parquet_path = (
        project_root
        / "data"
        / "processed"
        / "sales_evaluation.parquet"
    )

    if not parquet_path.exists():
        pytest.skip("Processed M5 Parquet file is not available.")

    dataframe = pd.read_parquet(parquet_path).head(10)

    batch = build_window_batch(
        dataframe=dataframe,
        context_length=28,
        horizon=7,
        stride=7,
    )

    assert batch.contexts.ndim == 3
    assert batch.contexts.shape[1:] == (28, 1)
    assert batch.targets.ndim == 2
    assert batch.targets.shape[1] == 7
    assert not torch.isnan(batch.contexts).any()
    assert not torch.isnan(batch.targets).any()