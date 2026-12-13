
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

FEATURE_PATH = (
    DATA_DIR / "features" / "machine_features.parquet"
)

FAILURE_PATH = DATA_DIR / "failures.parquet"

SPLIT_PATH = (
    PROJECT_ROOT
    / "results"
    / "failure_analysis"
    / "temporal_split.json"
)

FEATURE_REPORT_PATH = (
    PROJECT_ROOT
    / "results"
    / "feature_engineering"
    / "feature_report.json"
)

OUTPUT_DIR = DATA_DIR / "training"

REPORT_DIR = (
    PROJECT_ROOT / "results" / "training_preparation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

COMPONENTS = ["comp1", "comp2", "comp3", "comp4"]

TARGET_COLUMNS = [
    f"target_{component}"
    for component in COMPONENTS
]

ID_COLUMNS = ["datetime", "machineID"]

PREDICTION_HORIZON = 24

HORIZON = pd.Timedelta(hours=PREDICTION_HORIZON)

RANDOM_SEED = 42


# ============================================================
# 1. LOAD DATASETS
# ============================================================

def load_data():

    print("\nLoading feature dataset...")

    features = pd.read_parquet(FEATURE_PATH)
    failures = pd.read_parquet(FAILURE_PATH)

    with open(SPLIT_PATH, "r") as file:
        split_config = json.load(file)

    with open(FEATURE_REPORT_PATH, "r") as file:
        feature_report = json.load(file)

    feature_columns = feature_report["feature_columns"]

    if len(feature_columns) != 97:
        raise ValueError("Expected 97 input features.")

    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Duplicate feature names.")

    expected_columns = set(
        ID_COLUMNS + feature_columns
    )

    if set(features.columns) != expected_columns:
        raise ValueError(
            "Feature dataset schema mismatch."
        )

    if features.duplicated(
        subset=ID_COLUMNS
    ).any():
        raise ValueError(
            "Duplicate machine-time keys detected."
        )

    if (
        split_config["prediction_horizon_hours"]
        != PREDICTION_HORIZON
    ):
        raise ValueError(
            "Prediction horizon mismatch."
        )

    features["datetime"] = pd.to_datetime(
        features["datetime"]
    )

    failures["datetime"] = pd.to_datetime(
        failures["datetime"]
    )

    print(f"Feature rows: {len(features):,}")
    print(f"Input features: {len(feature_columns)}")
    print(f"Failure events: {len(failures):,}")

    return (
        features,
        failures,
        split_config,
        feature_columns
    )


# ============================================================
# 2. GENERATE FAILURE TARGETS
# ============================================================

def create_failure_targets(features, failures):

    print("\n" + "=" * 70)
    print("CREATING FAILURE TARGETS")
    print("=" * 70)

    features = features.sort_values(
        ["machineID", "datetime"]
    ).reset_index(drop=True)

    for target in TARGET_COLUMNS:

        features[target] = np.zeros(
            len(features),
            dtype=np.int8
        )

    failure_groups = {
        (machine_id, str(component)): np.sort(
            group["datetime"].to_numpy(
                dtype="datetime64[ns]"
            )
        )
        for (machine_id, component), group
        in failures.groupby(
            ["machineID", "failure"],
            observed=True
        )
    }

    horizon = np.timedelta64(
        PREDICTION_HORIZON, "h"
    )

    for machine_id, machine_data in features.groupby(
        "machineID"
    ):

        row_indices = machine_data.index

        timestamps = machine_data["datetime"].to_numpy(
            dtype="datetime64[ns]"
        )

        future_limit = timestamps + horizon

        for component in COMPONENTS:

            event_times = failure_groups.get(
                (machine_id, component),
                np.array([], dtype="datetime64[ns]")
            )

            # Find failures strictly after the
            # current prediction timestamp.

            left = np.searchsorted(
                event_times,
                timestamps,
                side="right"
            )

            # Include failures occurring exactly
            # 24 hours after prediction.

            right = np.searchsorted(
                event_times,
                future_limit,
                side="right"
            )

            labels = (
                right > left
            ).astype("int8")

            features.loc[
                row_indices,
                f"target_{component}"
            ] = labels

    print("All four component targets generated.")

    return features


# ============================================================
# 3. CHRONOLOGICAL DATASET SPLITTING
# ============================================================

def create_splits(dataset, split_config):

    print("\n" + "=" * 70)
    print("CREATING CHRONOLOGICAL DATASET SPLITS")
    print("=" * 70)

    train_end = pd.Timestamp(
        split_config["training_end_exclusive"]
    )

    validation_end = pd.Timestamp(
        split_config["validation_end_exclusive"]
    )

    dataset_end = pd.Timestamp(
        split_config["dataset_end"]
    )

    timestamps = dataset["datetime"]

    future_end = timestamps + HORIZON

    machine_end = dataset.groupby(
        "machineID"
    )["datetime"].transform("max")

    # Training labels must remain inside
    # the training period.

    train_mask = (
        (timestamps < train_end)
        & (future_end < train_end)
        & (future_end <= machine_end)
    )

    # Validation labels must remain inside
    # the validation period.

    validation_mask = (
        (timestamps >= train_end)
        & (timestamps < validation_end)
        & (future_end < validation_end)
        & (future_end <= machine_end)
    )

    # Test observations must have a fully
    # observable future prediction horizon.

    test_mask = (
        (timestamps >= validation_end)
        & (future_end <= dataset_end)
        & (future_end <= machine_end)
    )

    overlap = (
        train_mask.astype("int8")
        + validation_mask.astype("int8")
        + test_mask.astype("int8")
    )

    if (overlap > 1).any():
        raise ValueError("Dataset partitions overlap.")

    splits = {
        "train": dataset.loc[train_mask]
        .reset_index(drop=True),

        "validation": dataset.loc[validation_mask]
        .reset_index(drop=True),

        "test": dataset.loc[test_mask]
        .reset_index(drop=True)
    }

    retained_rows = sum(
        len(frame) for frame in splits.values()
    )

    removed_rows = len(dataset) - retained_rows

    for name, frame in splits.items():

        if frame.empty:
            raise ValueError(
                f"{name} dataset is empty."
            )

        print(f"\n{name.upper()}:")
        print(f"Rows: {len(frame):,}")
        print(f"Start: {frame['datetime'].min()}")
        print(f"End: {frame['datetime'].max()}")

    print(f"\nOriginal rows: {len(dataset):,}")
    print(f"Boundary rows removed: {removed_rows:,}")
    print(f"Retained rows: {retained_rows:,}")

    return splits, removed_rows


# ============================================================
# 4. VALIDATE SUPERVISED DATASETS
# ============================================================

def validate_splits(splits, feature_columns):

    print("\n" + "=" * 70)
    print("VALIDATING DATASETS")
    print("=" * 70)

    expected_columns = set(
        ID_COLUMNS
        + feature_columns
        + TARGET_COLUMNS
    )

    for name, frame in splits.items():

        if set(frame.columns) != expected_columns:

            raise ValueError(
                f"{name}: Incorrect column schema."
            )

        if frame.isna().any().any():

            raise ValueError(
                f"{name}: Missing values detected."
            )

        if frame.duplicated(
            subset=ID_COLUMNS
        ).any():

            raise ValueError(
                f"{name}: Duplicate keys detected."
            )

        for target in TARGET_COLUMNS:

            if not frame[target].isin([0, 1]).all():

                raise ValueError(
                    f"{name}: Invalid target values."
                )

            if frame[target].nunique() != 2:

                raise ValueError(
                    f"{name}: {target} does not "
                    "contain both classes."
                )

        for column in feature_columns:

            if not np.isfinite(
                frame[column].to_numpy()
            ).all():

                raise ValueError(
                    f"{name}: Non-finite values "
                    f"in {column}."
                )

        print(f"{name}: All checks PASSED.")

    if not (
        splits["train"]["datetime"].max()
        + HORIZON
        < splits["validation"]["datetime"].min()
    ):
        raise ValueError(
            "Training horizon overlaps validation."
        )

    if not (
        splits["validation"]["datetime"].max()
        + HORIZON
        < splits["test"]["datetime"].min()
    ):
        raise ValueError(
            "Validation horizon overlaps testing."
        )


# ============================================================
# 5. VERIFY GENERATED TARGET LABELS
# ============================================================

def verify_targets(splits, failures):

    print("\n" + "=" * 70)
    print("VERIFYING TARGET LABELS")
    print("=" * 70)

    rng = np.random.default_rng(RANDOM_SEED)

    checked = 0

    for name, frame in splits.items():

        for component in COMPONENTS:

            target = f"target_{component}"

            component_failures = failures.loc[
                failures["failure"] == component
            ]

            for label in [0, 1]:

                candidate_indices = frame.index[
                    frame[target] == label
                ].to_numpy()

                sample_size = min(
                    10,
                    len(candidate_indices)
                )

                selected = rng.choice(
                    candidate_indices,
                    size=sample_size,
                    replace=False
                )

                for index in selected:

                    row = frame.loc[index]

                    timestamp = row["datetime"]

                    matching = component_failures.loc[
                        (
                            component_failures["machineID"]
                            == row["machineID"]
                        )
                        & (
                            component_failures["datetime"]
                            > timestamp
                        )
                        & (
                            component_failures["datetime"]
                            <= timestamp + HORIZON
                        )
                    ]

                    expected = int(
                        not matching.empty
                    )

                    actual = int(row[target])

                    if expected != actual:

                        raise ValueError(
                            f"Incorrect target in {name}: "
                            f"machine {row['machineID']}, "
                            f"{timestamp}, {component}"
                        )

                    checked += 1

    print(f"Verified target examples: {checked}")
    print("Sampled target verification PASSED.")

    return checked


# ============================================================
# 6. ANALYZE CLASS DISTRIBUTION
# ============================================================

def analyze_class_distribution(splits):

    print("\n" + "=" * 70)
    print("TARGET CLASS DISTRIBUTION")
    print("=" * 70)

    results = []

    for name, frame in splits.items():

        for component in COMPONENTS:

            target = f"target_{component}"

            positive = int(frame[target].sum())

            negative = len(frame) - positive

            positive_percentage = (
                positive / len(frame) * 100
            )

            results.append({
                "split": name,
                "component": component,
                "total_rows": len(frame),
                "positive_rows": positive,
                "negative_rows": negative,
                "positive_percentage": (
                    positive_percentage
                ),
                "negative_positive_ratio": (
                    negative / positive
                    if positive > 0 else None
                )
            })

    distribution = pd.DataFrame(results)

    print(
        distribution.round(4).to_string(index=False)
    )

    distribution.to_csv(
        REPORT_DIR / "class_distribution.csv",
        index=False
    )

    return distribution


# ============================================================
# 7. ANALYZE MULTIPLE COMPONENT TARGETS
# ============================================================

def analyze_multiple_targets(splits):

    print("\n" + "=" * 70)
    print("MULTIPLE COMPONENT TARGET ANALYSIS")
    print("=" * 70)

    results = []

    for name, frame in splits.items():

        counts = frame[TARGET_COLUMNS].sum(axis=1)

        results.append({
            "split": name,
            "no_upcoming_failure": int(
                (counts == 0).sum()
            ),
            "one_component": int(
                (counts == 1).sum()
            ),
            "two_components": int(
                (counts == 2).sum()
            ),
            "three_components": int(
                (counts == 3).sum()
            ),
            "four_components": int(
                (counts == 4).sum()
            ),
            "multiple_components": int(
                (counts > 1).sum()
            )
        })

    summary = pd.DataFrame(results)

    print(summary.to_string(index=False))

    summary.to_csv(
        REPORT_DIR / "multiple_target_summary.csv",
        index=False
    )

    return summary


# ============================================================
# 8. SAVE DATASETS AND REPORTS
# ============================================================

def save_datasets(
    splits,
    feature_columns,
    split_config,
    removed_rows,
    distribution,
    multiple_targets,
    verified_examples
):

    print("\n" + "=" * 70)
    print("SAVING TRAINING DATASETS")
    print("=" * 70)

    split_summary = []

    for name, frame in splits.items():

        output_path = (
            OUTPUT_DIR / f"{name}.parquet"
        )

        frame.to_parquet(
            output_path,
            index=False,
            engine="pyarrow",
            compression="snappy"
        )

        parquet_file = pq.ParquetFile(
            output_path
        )

        if (
            parquet_file.metadata.num_rows
            != len(frame)
        ):
            raise ValueError(
                f"{name}: Saved row count mismatch."
            )

        if (
            parquet_file.schema_arrow.names
            != list(frame.columns)
        ):
            raise ValueError(
                f"{name}: Saved schema mismatch."
            )

        file_size = (
            output_path.stat().st_size
            / (1024 ** 2)
        )

        split_summary.append({
            "split": name,
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "start": str(frame["datetime"].min()),
            "end": str(frame["datetime"].max()),
            "file_size_mb": round(file_size, 3)
        })

        print(
            f"Saved: {output_path.name} "
            f"({len(frame):,} rows)"
        )

    model_schema = {
        "input_features": feature_columns,
        "target_columns": TARGET_COLUMNS,
        "identification_columns": ID_COLUMNS,
        "prediction_horizon_hours": (
            PREDICTION_HORIZON
        )
    }

    with open(
        OUTPUT_DIR / "model_schema.json",
        "w"
    ) as file:

        json.dump(model_schema, file, indent=4)

    report = {
        "status": "PASSED",
        "input_feature_count": len(feature_columns),
        "target_count": len(TARGET_COLUMNS),
        "prediction_horizon_hours": (
            PREDICTION_HORIZON
        ),
        "boundary_rows_removed": int(removed_rows),
        "verified_target_examples": verified_examples,
        "temporal_split": split_config,
        "datasets": split_summary,
        "class_distribution": distribution.to_dict(
            orient="records"
        ),
        "multiple_targets": multiple_targets.to_dict(
            orient="records"
        )
    }

    with open(
        REPORT_DIR / "training_preparation_report.json",
        "w"
    ) as file:

        json.dump(report, file, indent=4)

    pd.DataFrame(split_summary).to_csv(
        REPORT_DIR / "split_summary.csv",
        index=False
    )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("MaintAI - Training Dataset Preparation")
    print("=" * 70)

    (
        features,
        failures,
        split_config,
        feature_columns
    ) = load_data()

    dataset = create_failure_targets(
        features,
        failures
    )

    del features

    splits, removed_rows = create_splits(
        dataset,
        split_config
    )

    del dataset

    validate_splits(
        splits,
        feature_columns
    )

    verified_examples = verify_targets(
        splits,
        failures
    )

    distribution = analyze_class_distribution(
        splits
    )

    multiple_targets = analyze_multiple_targets(
        splits
    )

    save_datasets(
        splits,
        feature_columns,
        split_config,
        removed_rows,
        distribution,
        multiple_targets,
        verified_examples
    )

    print("\n" + "=" * 70)
    print("TRAINING DATA PREPARATION COMPLETED")
    print(f"Datasets saved in: {OUTPUT_DIR}")
    print(f"Reports saved in: {REPORT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
