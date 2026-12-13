
from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "features"
REPORT_DIR = PROJECT_ROOT / "results" / "feature_engineering"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = ["volt", "rotate", "pressure", "vibration"]

COMPONENTS = [
    "comp1", "comp2", "comp3", "comp4"
]

ERROR_TYPES = [
    "error1", "error2", "error3",
    "error4", "error5"
]

MACHINE_MODELS = [
    "model1", "model2", "model3", "model4"
]

ROLLING_WINDOWS = [3, 12, 24, 48]
MIN_MAX_WINDOWS = [12, 24]
DIFFERENCE_WINDOWS = [1, 3, 24]
ERROR_WINDOWS = [3, 12, 24, 48]


# ============================================================
# 1. LOAD VALIDATED DATASETS
# ============================================================

def load_data():

    print("\nLoading processed datasets...")

    telemetry = pd.read_parquet(
        DATA_DIR / "telemetry.parquet"
    )

    errors = pd.read_parquet(
        DATA_DIR / "errors.parquet"
    )

    maintenance = pd.read_parquet(
        DATA_DIR / "maintenance.parquet"
    )

    machines = pd.read_parquet(
        DATA_DIR / "machines.parquet"
    )

    print(f"Telemetry: {len(telemetry):,}")
    print(f"Errors: {len(errors):,}")
    print(f"Maintenance: {len(maintenance):,}")
    print(f"Machines: {len(machines):,}")

    # Failure records are intentionally not loaded.
    # They will be used separately for target creation.

    return telemetry, errors, maintenance, machines


# ============================================================
# 2. SENSOR FEATURE ENGINEERING
# ============================================================

def create_sensor_features(machine_data):

    features = {}

    for sensor in SENSORS:

        values = machine_data[sensor]

        # Current sensor reading
        features[sensor] = values

        # Historical rolling mean and standard deviation
        for window in ROLLING_WINDOWS:

            rolling = values.rolling(
                window=window,
                min_periods=window
            )

            features[f"{sensor}_mean_{window}h"] = (
                rolling.mean()
            )

            features[f"{sensor}_std_{window}h"] = (
                rolling.std()
            )

        # Historical minimum and maximum
        for window in MIN_MAX_WINDOWS:

            rolling = values.rolling(
                window=window,
                min_periods=window
            )

            features[f"{sensor}_min_{window}h"] = (
                rolling.min()
            )

            features[f"{sensor}_max_{window}h"] = (
                rolling.max()
            )

        # Change relative to past readings
        for lag in DIFFERENCE_WINDOWS:

            features[f"{sensor}_diff_{lag}h"] = (
                values.diff(lag)
            )

    return pd.DataFrame(
        features,
        index=machine_data.index
    )


# ============================================================
# 3. ERROR HISTORY FEATURES
# ============================================================

def create_error_features(machine_data, machine_errors):

    features = {}

    timestamps = machine_data.index.to_numpy(
        dtype="datetime64[ns]"
    )

    for error_type in ERROR_TYPES:

        event_times = machine_errors.loc[
            machine_errors["errorID"] == error_type,
            "datetime"
        ].to_numpy(dtype="datetime64[ns]")

        event_times = np.sort(event_times)

        # Include only errors observed at or before
        # the current prediction timestamp.

        right = np.searchsorted(
            event_times,
            timestamps,
            side="right"
        )

        for window in ERROR_WINDOWS:

            lower_bound = (
                timestamps
                - np.timedelta64(window, "h")
            )

            left = np.searchsorted(
                event_times,
                lower_bound,
                side="right"
            )

            counts = right - left

            features[
                f"{error_type}_count_{window}h"
            ] = counts.astype("int32")

    return pd.DataFrame(
        features,
        index=machine_data.index
    )


# ============================================================
# 4. MAINTENANCE HISTORY FEATURES
# ============================================================

def create_maintenance_features(
    machine_data,
    machine_maintenance
):

    features = {}

    timestamps = machine_data.index.to_numpy(
        dtype="datetime64[ns]"
    )

    for component in COMPONENTS:

        replacement_times = (
            machine_maintenance.loc[
                machine_maintenance["comp"] == component,
                "datetime"
            ].to_numpy(dtype="datetime64[ns]")
        )

        replacement_times = np.sort(
            replacement_times
        )

        # Latest replacement at or before
        # the current prediction timestamp.

        indices = (
            np.searchsorted(
                replacement_times,
                timestamps,
                side="right"
            )
            - 1
        )

        has_history = indices >= 0

        # -1 means no recorded previous replacement.
        # It does NOT mean the component has negative age.

        hours_since = np.full(
            len(timestamps),
            -1.0,
            dtype=np.float32
        )

        if len(replacement_times) > 0:

            valid_indices = indices[has_history]

            elapsed = (
                timestamps[has_history]
                - replacement_times[valid_indices]
            ) / np.timedelta64(1, "h")

            hours_since[has_history] = elapsed

        features[
            f"hours_since_{component}_replacement"
        ] = hours_since

        features[
            f"{component}_maintenance_history_known"
        ] = has_history.astype("int8")

    return pd.DataFrame(
        features,
        index=machine_data.index
    )


# ============================================================
# 5. MACHINE METADATA FEATURES
# ============================================================

def create_machine_features(
    machine_data,
    machine_metadata
):

    features = {
        "age": np.full(
            len(machine_data),
            machine_metadata["age"],
            dtype=np.int32
        )
    }

    actual_model = str(
        machine_metadata["model"]
    )

    for model in MACHINE_MODELS:

        features[f"is_{model}"] = np.full(
            len(machine_data),
            int(actual_model == model),
            dtype=np.int8
        )

    return pd.DataFrame(
        features,
        index=machine_data.index
    )


# ============================================================
# 6. PROCESS ONE MACHINE
# ============================================================

def process_machine(
    machine_id,
    machine_data,
    machine_errors,
    machine_maintenance,
    machine_metadata
):

    machine_data = (
        machine_data
        .sort_values("datetime")
        .set_index("datetime")
    )

    # Rolling features assume consecutive hourly data.

    intervals = (
        machine_data.index.to_series()
        .diff()
        .dropna()
    )

    if not (
        intervals == pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            f"Machine {machine_id}: "
            "Irregular telemetry intervals."
        )

    sensor_features = create_sensor_features(
        machine_data
    )

    error_features = create_error_features(
        machine_data,
        machine_errors
    )

    maintenance_features = (
        create_maintenance_features(
            machine_data,
            machine_maintenance
        )
    )

    metadata_features = create_machine_features(
        machine_data,
        machine_metadata
    )

    combined = pd.concat(
        [
            sensor_features,
            error_features,
            maintenance_features,
            metadata_features
        ],
        axis=1
    )

    combined.insert(
        0,
        "machineID",
        np.int32(machine_id)
    )

    combined = combined.reset_index()

    return combined


# ============================================================
# 7. BUILD FEATURES FOR ALL MACHINES
# ============================================================

def build_features(
    telemetry,
    errors,
    maintenance,
    machines
):

    print("\n" + "=" * 70)
    print("GENERATING MACHINE FEATURES")
    print("=" * 70)

    error_groups = {
        machine_id: group
        for machine_id, group
        in errors.groupby("machineID")
    }

    maintenance_groups = {
        machine_id: group
        for machine_id, group
        in maintenance.groupby("machineID")
    }

    machine_lookup = machines.set_index(
        "machineID"
    )

    machine_results = []

    for index, (machine_id, machine_data) in enumerate(
        telemetry.groupby("machineID"),
        start=1
    ):

        machine_errors = error_groups.get(
            machine_id,
            errors.iloc[0:0]
        )

        machine_maintenance = (
            maintenance_groups.get(
                machine_id,
                maintenance.iloc[0:0]
            )
        )

        machine_metadata = machine_lookup.loc[
            machine_id
        ]

        machine_features = process_machine(
            machine_id,
            machine_data,
            machine_errors,
            machine_maintenance,
            machine_metadata
        )

        # Optimize feature memory usage before
        # combining all machines.

        float_columns = (
            machine_features
            .select_dtypes(include=["floating"])
            .columns
        )

        machine_features[float_columns] = (
            machine_features[float_columns]
            .astype("float32")
        )

        machine_results.append(
            machine_features
        )

        if index % 10 == 0:
            print(f"Processed {index} machines")

    features = pd.concat(
        machine_results,
        ignore_index=True
    )

    return features


# ============================================================
# 8. VALIDATE FEATURE DATASET
# ============================================================

def validate_features(features):

    print("\n" + "=" * 70)
    print("FEATURE VALIDATION")
    print("=" * 70)

    original_rows = len(features)

    # The longest rolling window is 48 hours.
    # The first 47 observations of each machine
    # do not have sufficient history.

    missing_rows = features.isna().any(axis=1)

    expected_warmup = (
        features.groupby("machineID")
        .cumcount()
        < max(ROLLING_WINDOWS) - 1
    )

    unexpected_missing = (
        missing_rows & ~expected_warmup
    )

    if unexpected_missing.any():

        raise ValueError(
            "Unexpected missing features found "
            "outside the warm-up period."
        )

    # Error and maintenance history use explicit
    # availability conventions; they are not imputed.

    features = features.loc[
        ~expected_warmup
    ].copy()

    features = features.reset_index(drop=True)

    removed_rows = original_rows - len(features)

    duplicate_keys = features.duplicated(
        subset=["machineID", "datetime"]
    ).sum()

    if duplicate_keys > 0:
        raise ValueError(
            "Duplicate machine-time keys detected."
        )

    feature_columns = [
        column
        for column in features.columns
        if column not in ["datetime", "machineID"]
    ]

    missing_values = int(
        features[feature_columns]
        .isna()
        .sum()
        .sum()
    )

    if missing_values > 0:
        raise ValueError(
            "Missing values remain after validation."
        )

    # Check finite values one column at a time
    # to avoid allocating a large temporary matrix.

    for column in feature_columns:

        if not np.isfinite(
            features[column].to_numpy()
        ).all():

            raise ValueError(
                f"Non-finite values in {column}"
            )

    print(f"Original rows: {original_rows:,}")
    print(f"Warm-up rows removed: {removed_rows:,}")
    print(f"Final feature rows: {len(features):,}")
    print(f"Input features: {len(feature_columns)}")
    print(f"Missing values: {missing_values}")
    print(f"Duplicate machine-time keys: {duplicate_keys}")

    if len(feature_columns) != 97:
        raise ValueError(
            f"Expected 97 features, "
            f"found {len(feature_columns)}."
        )

    return features, feature_columns, removed_rows


# ============================================================
# 9. SAVE FEATURES AND REPORT
# ============================================================

def save_results(
    features,
    feature_columns,
    removed_rows
):

    print("\n" + "=" * 70)
    print("SAVING FEATURE DATASET")
    print("=" * 70)

    output_path = (
        OUTPUT_DIR / "machine_features.parquet"
    )

    features.to_parquet(
        output_path,
        index=False,
        engine="pyarrow",
        compression="snappy"
    )

    feature_schema = pd.DataFrame({
        "feature_name": feature_columns,
        "data_type": [
            str(features[column].dtype)
            for column in feature_columns
        ]
    })

    feature_schema.to_csv(
        REPORT_DIR / "feature_schema.csv",
        index=False
    )

    statistics = (
        features[feature_columns]
        .describe()
        .transpose()
    )

    statistics.to_csv(
        REPORT_DIR / "feature_statistics.csv"
    )

    memory_mb = (
        features.memory_usage(deep=True).sum()
        / (1024 ** 2)
    )

    file_size_mb = (
        output_path.stat().st_size
        / (1024 ** 2)
    )

    report = {
        "status": "PASSED",
        "feature_rows": int(len(features)),
        "input_feature_count": len(feature_columns),
        "identification_columns": [
            "datetime",
            "machineID"
        ],
        "warmup_rows_removed": int(removed_rows),
        "rolling_windows_hours": ROLLING_WINDOWS,
        "error_windows_hours": ERROR_WINDOWS,
        "missing_values": 0,
        "duplicate_machine_time_keys": 0,
        "failure_labels_included": False,
        "memory_mb": round(float(memory_mb), 3),
        "parquet_size_mb": round(file_size_mb, 3),
        "feature_columns": feature_columns,
        "maintenance_unknown_value": -1
    }

    with open(
        REPORT_DIR / "feature_report.json",
        "w"
    ) as file:

        json.dump(report, file, indent=4)

    features.head(20).to_csv(
        REPORT_DIR / "feature_sample.csv",
        index=False
    )

    print(f"Saved: {output_path}")
    print(f"Memory consumption: {memory_mb:.2f} MB")
    print(f"Parquet size: {file_size_mb:.2f} MB")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("MaintAI - Feature Engineering")
    print("=" * 70)

    telemetry, errors, maintenance, machines = (
        load_data()
    )

    features = build_features(
        telemetry,
        errors,
        maintenance,
        machines
    )

    features, feature_columns, removed_rows = (
        validate_features(features)
    )

    save_results(
        features,
        feature_columns,
        removed_rows
    )

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
    print(f"Feature dataset: {OUTPUT_DIR}")
    print(f"Reports: {REPORT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
