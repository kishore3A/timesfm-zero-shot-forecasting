# Phase 1 Completion Summary

## Objective

Phase 1 established the infrastructure and preprocessing foundation for the
TimesFM zero-shot forecasting project.

## Completed work

### Environment

- Created a Python 3.10 development environment.
- Created a CPU-compatible Docker image.
- Configured Docker Compose for reproducible execution.
- Validated PyTorch, Transformers and Accelerate imports.

### Data ingestion

- Selected the M5 retail forecasting dataset.
- Retained raw CSV data unchanged.
- Converted the four source datasets to compressed Parquet format.
- Created a repeatable ingestion and profiling script.

### Data exploration and schema

- Completed an exploratory data analysis notebook.
- Generated an HTML data-profiling report.
- Profiled entity identifiers, data types, null counts and numerical ranges.
- Generated and validated a strict JSON data contract.

### Data preprocessing

- Implemented causal forward-fill imputation.
- Prevented backward-fill and future-data leakage.
- Implemented vectorised rolling-window generation.
- Generated context tensors with shape `[batch, context, 1]`.
- Preserved bidirectional mappings between series IDs and tensor indices.
- Implemented chronological splitting without shuffling.

### Testing

- Tested causal imputation.
- Tested leading missing values.
- Tested tensor shapes.
- Tested context and target separation.
- Tested chronological ordering.
- Tested bidirectional metadata routing.
- Executed the tests locally and in Docker.

## Technical decisions

The project uses a CPU Docker environment because the development machine does
not contain a compatible NVIDIA GPU.

Backward filling is prohibited in the forecasting pipeline because it can
introduce future information into earlier timestamps.

Development initially uses a subset of M5 series to reduce processing time.
The same pipeline can later be scaled to larger batches.

## Phase 1 outcome

The project now has a reproducible and tested input pipeline that converts raw
M5 sales data into time-series context tensors suitable for later TimesFM
inference.

## Next phase

Phase 2 will focus on:

- loading the TimesFM model;
- selecting CPU or CUDA automatically;
- generating zero-shot predictions;
- mapping predictions back to timestamps and series IDs;
- producing point and quantile forecast outputs.