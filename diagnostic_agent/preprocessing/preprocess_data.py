
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "results" / "preprocessing"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = ["volt", "rotate", "pressure", "vibration"]

COMPONENTS = ["comp1", "comp2", "comp3", "comp4"]

ERROR_TYPES = [
    "error1",
    "error2",
    "error3",
    "error4",
    "error5"
]

MACHINE_MODELS = [
    "model1",
    "model2",
    "model3",
    "model4"
]

DATASETS = {
    "telemetry": {
        "filename": "PdM_telemetry.csv",
        "columns": [
            "datetime",
            "machineID",
            "volt",
            "rotate",
            "pressure",
            "vibration"
        ]
    },
    "errors": {
        "filename": "PdM_errors.csv",
        "columns": [
            "datetime",
            "machineID",
            "errorID"
        ]
    },
    "maintenance": {
        "filename": "PdM_maint.csv",
        "columns": [
            "datetime",
            "machineID",
            "comp"
        ]
    },
    "failures": {
        "filename": "PdM_failures.csv",
        "columns": [
            "datetime",
            "machineID",
            "failure"
        ]
    },
    "machines": {
        "filename": "PdM_machines.csv",
        "columns": [
            "machineID",
            "model",
            "age"
        ]
    }
}


# ============================================================
# 1. LOAD AND VALIDATE DATASETS
# ============================================================

def load_dataset(name, config):

    file_path = RAW_DIR / config["filename"]

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing dataset: {file_path}"
        )

    df = pd.read_csv(file_path)

    expected_columns = set(config["columns"])
    actual_columns = set(df.columns)

    if expected_columns != actual_columns:
        raise ValueError(
            f"{name}: Unexpected dataset columns.\n"
            f"Expected: {expected_columns}\n"
            f"Found: {actual_columns}"
        )

    if df.empty:
        raise ValueError(
            f"{name}: Dataset is empty."
        )

    print(f"Loaded {name}: {len(df):,} rows")

    return df


# ============================================================
# 2. BASIC DATA VALIDATION
# ============================================================

def validate_basic_quality(df, name):

    missing_values = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    if missing_values > 0:
        raise ValueError(
            f"{name}: Found {missing_values} missing values."
        )

    if duplicate_rows > 0:
        raise ValueError(
            f"{name}: Found {duplicate_rows} duplicate rows."
        )

    print(
        f"{name}: Missing values and duplicates check passed."
    )


# ============================================================
# 3. VALIDATE INTEGER COLUMNS
# ============================================================

def validate_integer_column(series, name):

    values = pd.to_numeric(
        series,
        errors="raise"
    )

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name}: Non-finite numerical values detected."
        )

    if not (values % 1 == 0).all():
        raise ValueError(
            f"{name}: Non-integer values detected."
        )

    limits = np.iinfo(np.int32)

    if (
        (values < limits.min).any()
        or (values > limits.max).any()
    ):
        raise ValueError(
            f"{name}: Integer values exceed supported range."
        )

    return values.astype("int32")


# ============================================================
# 4. TIMESTAMP AND ID CONVERSION
# ============================================================

def convert_common_columns(df, name):

    df = df.copy()

    if "datetime" in df.columns:

        df["datetime"] = pd.to_datetime(
            df["datetime"],
            errors="coerce"
        )

        if df["datetime"].isna().any():
            raise ValueError(
                f"{name}: Invalid timestamps detected."
            )

    df["machineID"] = validate_integer_column(
        df["machineID"],
        f"{name}.machineID"
    )

    if (df["machineID"] <= 0).any():
        raise ValueError(
            f"{name}: Invalid machine IDs detected."
        )

    return df


# ============================================================
# 5. VALIDATE CATEGORY VALUES
# ============================================================

def validate_categories(
    df,
    column,
    allowed_values,
    name
):

    actual_values = set(
        df[column].unique()
    )

    invalid_values = (
        actual_values - set(allowed_values)
    )

    if invalid_values:
        raise ValueError(
            f"{name}: Invalid values in {column}: "
            f"{invalid_values}"
        )

    df[column] = pd.Categorical(
        df[column],
        categories=allowed_values
    )

    print(
        f"{name}: {column} categories validated."
    )

    return df


# ============================================================
# 6. TELEMETRY PREPROCESSING
# ============================================================

def preprocess_telemetry(df):

    print("\nPreprocessing telemetry...")

    df = convert_common_columns(
        df,
        "telemetry"
    )

    for sensor in SENSORS:

        df[sensor] = pd.to_numeric(
            df[sensor],
            errors="raise"
        )

        values = df[sensor].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Invalid numerical values in {sensor}"
            )

        if (
            np.abs(values)
            > np.finfo(np.float32).max
        ).any():
            raise ValueError(
                f"{sensor}: Values exceed float32 range."
            )

        df[sensor] = df[sensor].astype(
            "float32"
        )

    df = df.sort_values(
        ["machineID", "datetime"]
    ).reset_index(drop=True)

    duplicate_keys = df.duplicated(
        subset=["machineID", "datetime"]
    ).sum()

    if duplicate_keys > 0:
        raise ValueError(
            "Duplicate machine-time telemetry keys found."
        )

    intervals = (
        df.groupby("machineID")["datetime"]
        .diff()
        .dropna()
    )

    irregular_intervals = int(
        (intervals != pd.Timedelta(hours=1)).sum()
    )

    if irregular_intervals > 0:
        raise ValueError(
            f"Found {irregular_intervals} "
            "non-hourly telemetry intervals."
        )

    coverage = (
        df.groupby("machineID")
        .agg(
            records=("datetime", "size"),
            start=("datetime", "min"),
            end=("datetime", "max")
        )
    )

    coverage.to_csv(
        REPORT_DIR / "telemetry_coverage.csv"
    )

    # No automatic outlier removal.
    # Abnormal sensor readings may contain
    # valuable failure prediction signals.

    print("Telemetry continuity check passed.")
    print("All sensor measurements preserved.")

    return df


# ============================================================
# 7. ERROR PREPROCESSING
# ============================================================

def preprocess_errors(df):

    print("\nPreprocessing error records...")

    df = convert_common_columns(
        df,
        "errors"
    )

    df = validate_categories(
        df,
        "errorID",
        ERROR_TYPES,
        "errors"
    )

    # Preserve different errors occurring
    # at the same timestamp.

    df = df.sort_values(
        ["machineID", "datetime", "errorID"]
    ).reset_index(drop=True)

    return df


# ============================================================
# 8. MAINTENANCE PREPROCESSING
# ============================================================

def preprocess_maintenance(df):

    print("\nPreprocessing maintenance records...")

    df = convert_common_columns(
        df,
        "maintenance"
    )

    df = validate_categories(
        df,
        "comp",
        COMPONENTS,
        "maintenance"
    )

    # Preserve historical maintenance records,
    # including those before the telemetry period.

    df = df.sort_values(
        ["machineID", "datetime", "comp"]
    ).reset_index(drop=True)

    return df


# ============================================================
# 9. FAILURE PREPROCESSING
# ============================================================

def preprocess_failures(df):

    print("\nPreprocessing failure records...")

    df = convert_common_columns(
        df,
        "failures"
    )

    df = validate_categories(
        df,
        "failure",
        COMPONENTS,
        "failures"
    )

    # Preserve failure events separately.
    # They will be used to construct future labels.

    df = df.sort_values(
        ["machineID", "datetime", "failure"]
    ).reset_index(drop=True)

    return df


# ============================================================
# 10. MACHINE METADATA PREPROCESSING
# ============================================================

def preprocess_machines(df):

    print("\nPreprocessing machine metadata...")

    df = convert_common_columns(
        df,
        "machines"
    )

    df = validate_categories(
        df,
        "model",
        MACHINE_MODELS,
        "machines"
    )

    df["age"] = validate_integer_column(
        df["age"],
        "machines.age"
    )

    if (df["age"] < 0).any():
        raise ValueError(
            "Negative machine ages detected."
        )

    if df["machineID"].duplicated().any():
        raise ValueError(
            "Duplicate machine IDs in metadata."
        )

    df = df.sort_values(
        "machineID"
    ).reset_index(drop=True)

    return df


# ============================================================
# 11. CROSS-DATASET MACHINE ID VALIDATION
# ============================================================

def validate_machine_references(datasets):

    print("\nValidating cross-dataset machine IDs...")

    known_machines = set(
        datasets["machines"]["machineID"]
    )

    for name, df in datasets.items():

        actual_machines = set(
            df["machineID"]
        )

        unknown_machines = (
            actual_machines - known_machines
        )

        if unknown_machines:
            raise ValueError(
                f"{name}: Unknown machine IDs: "
                f"{unknown_machines}"
            )

        print(
            f"{name}: All machine references are valid."
        )

    telemetry_machines = set(
        datasets["telemetry"]["machineID"]
    )

    if telemetry_machines != known_machines:
        raise ValueError(
            "Some registered machines have no telemetry."
        )


# ============================================================
# 12. VALIDATE TEMPORAL SPLIT
# ============================================================

def validate_temporal_split(telemetry):

    split_path = (
        PROJECT_ROOT
        / "results"
        / "failure_analysis"
        / "temporal_split.json"
    )

    if not split_path.exists():
        raise FileNotFoundError(
            f"Temporal split file not found: {split_path}"
        )

    with open(split_path, "r") as file:
        split = json.load(file)

    dataset_start = pd.Timestamp(
        split["dataset_start"]
    )

    train_end = pd.Timestamp(
        split["training_end_exclusive"]
    )

    validation_end = pd.Timestamp(
        split["validation_end_exclusive"]
    )

    dataset_end = pd.Timestamp(
        split["dataset_end"]
    )

    actual_start = telemetry["datetime"].min()
    actual_end = telemetry["datetime"].max()

    if (
        actual_start != dataset_start
        or actual_end != dataset_end
    ):
        raise ValueError(
            "Telemetry date range does not match "
            "the existing temporal split."
        )

    if not (
        dataset_start
        < train_end
        < validation_end
        <= dataset_end
    ):
        raise ValueError(
            "Invalid chronological split boundaries."
        )

    if split["prediction_horizon_hours"] != 24:
        raise ValueError(
            "Unexpected prediction horizon."
        )

    timestamps = telemetry["datetime"]

    split_counts = {
        "training": int(
            (timestamps < train_end).sum()
        ),
        "validation": int(
            (
                (timestamps >= train_end)
                & (timestamps < validation_end)
            ).sum()
        ),
        "testing": int(
            (timestamps >= validation_end).sum()
        )
    }

    print("\nTemporal split validated:")

    for name, count in split_counts.items():
        print(f"{name}: {count:,} records")

    return split, split_counts


# ============================================================
# 13. SAVE PROCESSED DATASETS
# ============================================================

def save_datasets(datasets, original_stats):

    print("\n" + "=" * 70)
    print("SAVING PROCESSED DATASETS")
    print("=" * 70)

    summary = []

    for name, df in datasets.items():

        if len(df) != original_stats[name]["rows"]:
            raise ValueError(
                f"{name}: Unexpected row count change."
            )

        output_path = (
            PROCESSED_DIR / f"{name}.parquet"
        )

        df.to_parquet(
            output_path,
            index=False,
            engine="pyarrow",
            compression="snappy"
        )

        # Verify saved dataset.

        restored = pd.read_parquet(
            output_path
        )

        pd.testing.assert_frame_equal(
            df,
            restored,
            check_dtype=True
        )

        memory_after = (
            df.memory_usage(deep=True).sum()
            / (1024 ** 2)
        )

        file_size = (
            output_path.stat().st_size
            / (1024 ** 2)
        )

        memory_before = (
            original_stats[name]["memory_mb"]
        )

        summary.append({
            "dataset": name,
            "original_rows": (
                original_stats[name]["rows"]
            ),
            "processed_rows": len(df),
            "missing_values": int(
                df.isna().sum().sum()
            ),
            "duplicate_rows": int(
                df.duplicated().sum()
            ),
            "memory_before_mb": round(
                memory_before, 3
            ),
            "memory_after_mb": round(
                memory_after, 3
            ),
            "parquet_size_mb": round(
                file_size, 3
            ),
            "validation_status": "PASSED"
        })

        print(
            f"Saved and verified: {output_path.name}"
        )

    return pd.DataFrame(summary)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("MaintAI - Data Preprocessing Pipeline")
    print("=" * 70)

    datasets = {}
    original_stats = {}

    for name, config in DATASETS.items():

        df = load_dataset(name, config)

        validate_basic_quality(df, name)

        original_stats[name] = {
            "rows": len(df),
            "memory_mb": float(
                df.memory_usage(deep=True).sum()
                / (1024 ** 2)
            )
        }

        datasets[name] = df

    datasets["telemetry"] = preprocess_telemetry(
        datasets["telemetry"]
    )

    datasets["errors"] = preprocess_errors(
        datasets["errors"]
    )

    datasets["maintenance"] = preprocess_maintenance(
        datasets["maintenance"]
    )

    datasets["failures"] = preprocess_failures(
        datasets["failures"]
    )

    datasets["machines"] = preprocess_machines(
        datasets["machines"]
    )

    validate_machine_references(datasets)

    for name, df in datasets.items():
        validate_basic_quality(df, name)

    split, split_counts = validate_temporal_split(
        datasets["telemetry"]
    )

    summary = save_datasets(
        datasets,
        original_stats
    )

    summary.to_csv(
        REPORT_DIR / "preprocessing_summary.csv",
        index=False
    )

    report = {
        "status": "PASSED",
        "datasets_processed": len(datasets),
        "outlier_removal": False,
        "normalization": False,
        "temporal_split": split,
        "raw_telemetry_split_counts": split_counts,
        "datasets": summary.to_dict(
            orient="records"
        )
    }

    with open(
        REPORT_DIR / "preprocessing_report.json",
        "w"
    ) as file:
        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 70)
    print("PREPROCESSING SUMMARY")
    print("=" * 70)

    print(
        summary.to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("DATA PREPROCESSING COMPLETED SUCCESSFULLY")
    print(f"Processed datasets: {PROCESSED_DIR}")
    print(f"Reports: {REPORT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
