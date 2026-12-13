
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "results" / "failure_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = ["volt", "rotate", "pressure", "vibration"]
COMPONENTS = ["comp1", "comp2", "comp3", "comp4"]
ERROR_TYPES = ["error1", "error2", "error3", "error4", "error5"]

WINDOW_HOURS = 48
ERROR_WINDOW_HOURS = 24
PREDICTION_HORIZON = 24

TRAIN_RATIO = 0.60
VALIDATION_RATIO = 0.20

RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

sns.set_theme(style="whitegrid")

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 200


# ============================================================
# 1. LOAD DATASETS
# ============================================================

def load_data():

    print("\nLoading datasets...")

    telemetry = pd.read_csv(
        DATA_DIR / "PdM_telemetry.csv",
        parse_dates=["datetime"]
    )

    errors = pd.read_csv(
        DATA_DIR / "PdM_errors.csv",
        parse_dates=["datetime"]
    )

    maintenance = pd.read_csv(
        DATA_DIR / "PdM_maint.csv",
        parse_dates=["datetime"]
    )

    failures = pd.read_csv(
        DATA_DIR / "PdM_failures.csv",
        parse_dates=["datetime"]
    )

    machines = pd.read_csv(
        DATA_DIR / "PdM_machines.csv"
    )

    telemetry = telemetry.sort_values(
        ["machineID", "datetime"]
    ).reset_index(drop=True)

    errors = errors.sort_values(
        ["machineID", "datetime"]
    )

    failures = failures.sort_values(
        ["machineID", "datetime"]
    )

    return telemetry, errors, maintenance, failures, machines


# ============================================================
# 2. CHRONOLOGICAL DATASET SPLIT
# ============================================================

def create_temporal_split(telemetry):

    timestamps = (
        telemetry["datetime"]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    train_index = int(len(timestamps) * TRAIN_RATIO)

    validation_index = int(
        len(timestamps)
        * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    train_end = timestamps.iloc[train_index]
    validation_end = timestamps.iloc[validation_index]

    split = {
        "dataset_start": str(timestamps.iloc[0]),
        "training_end_exclusive": str(train_end),
        "validation_end_exclusive": str(validation_end),
        "dataset_end": str(timestamps.iloc[-1]),
        "prediction_horizon_hours": PREDICTION_HORIZON
    }

    with open(
        OUTPUT_DIR / "temporal_split.json",
        "w"
    ) as file:
        json.dump(split, file, indent=4)

    print("\n" + "=" * 70)
    print("CHRONOLOGICAL DATASET SPLIT")
    print("=" * 70)

    print("Training:")
    print(f"  {timestamps.iloc[0]} to before {train_end}")

    print("Validation:")
    print(f"  {train_end} to before {validation_end}")

    print("Testing:")
    print(f"  {validation_end} to {timestamps.iloc[-1]}")

    return train_end, validation_end


# ============================================================
# SAVE FIGURES
# ============================================================

def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {filename}")


# ============================================================
# 3. EXTRACT FAILURE AND MATCHED CONTROL WINDOWS
# ============================================================

def extract_windows(
    telemetry,
    errors,
    failures,
    train_end
):

    print("\n" + "=" * 70)
    print("EXTRACTING PRE-FAILURE AND CONTROL WINDOWS")
    print("=" * 70)

    telemetry_groups = {
        machine_id: group.set_index("datetime").sort_index()
        for machine_id, group
        in telemetry.groupby("machineID")
    }

    error_groups = {
        machine_id: group
        for machine_id, group
        in errors.groupby("machineID")
    }

    failure_groups = {
        machine_id: group["datetime"].to_numpy(
            dtype="datetime64[ns]"
        )
        for machine_id, group
        in failures.groupby("machineID")
    }

    eligible_controls = {}

    window_delta = pd.Timedelta(hours=WINDOW_HOURS)

    future_delta = pd.Timedelta(
        hours=PREDICTION_HORIZON
    )

    # Identify eligible control timestamps for each machine.
    # Controls must have no recorded failure during the
    # preceding 48 hours or following 24 hours.

    for machine_id, machine_data in telemetry_groups.items():

        times = machine_data.index.to_numpy(
            dtype="datetime64[ns]"
        )

        machine_failures = np.sort(
            failure_groups.get(
                machine_id,
                np.array([], dtype="datetime64[ns]")
            )
        )

        lower = times - np.timedelta64(
            WINDOW_HOURS, "h"
        )

        upper = times + np.timedelta64(
            PREDICTION_HORIZON, "h"
        )

        left = np.searchsorted(
            machine_failures,
            lower,
            side="left"
        )

        right = np.searchsorted(
            machine_failures,
            upper,
            side="right"
        )

        valid = (
            (left == right)
            & (
                times >= times[0]
                + np.timedelta64(WINDOW_HOURS, "h")
            )
            & (
                upper < np.datetime64(train_end)
            )
        )

        eligible_controls[machine_id] = times[valid]

    summary_rows = []
    timeline_rows = []
    skipped = 0
    pair_id = 0

    def summarize_window(
        machine_id,
        end_time,
        component,
        window_type,
        pair_id
    ):

        machine_data = telemetry_groups[machine_id]

        start_time = end_time - window_delta

        history = machine_data.loc[
            (machine_data.index >= start_time)
            & (machine_data.index < end_time),
            SENSORS
        ].copy()

        if len(history) != WINDOW_HOURS:
            return None, None

        row = {
            "pair_id": pair_id,
            "machineID": machine_id,
            "reference_time": end_time,
            "component": component,
            "window_type": window_type
        }

        # Calculate sensor statistics.

        for sensor in SENSORS:

            values = history[sensor]

            row[f"{sensor}_mean"] = values.mean()
            row[f"{sensor}_std"] = values.std()
            row[f"{sensor}_min"] = values.min()
            row[f"{sensor}_max"] = values.max()

            row[f"{sensor}_change"] = (
                values.iloc[-1] - values.iloc[0]
            )

        # Count errors during the previous 24 hours.

        machine_errors = error_groups.get(machine_id)

        error_counts = {}

        if machine_errors is not None:

            recent_errors = machine_errors.loc[
                (
                    machine_errors["datetime"]
                    >= end_time
                    - pd.Timedelta(
                        hours=ERROR_WINDOW_HOURS
                    )
                )
                & (
                    machine_errors["datetime"]
                    < end_time
                )
            ]

            error_counts = (
                recent_errors["errorID"]
                .value_counts()
                .to_dict()
            )

        for error_type in ERROR_TYPES:

            row[f"{error_type}_count"] = int(
                error_counts.get(error_type, 0)
            )

        row["total_errors"] = sum(
            row[f"{error_type}_count"]
            for error_type in ERROR_TYPES
        )

        # Store individual hourly measurements
        # for temporal failure analysis.

        history = history.reset_index()

        history["hours_before_event"] = (
            history["datetime"] - end_time
        ).dt.total_seconds() / 3600

        history["machineID"] = machine_id
        history["component"] = component
        history["window_type"] = window_type
        history["pair_id"] = pair_id

        return row, history

    # Process each training-period failure event.

    for event in failures.itertuples(index=False):

        machine_id = event.machineID
        failure_time = event.datetime
        component = event.failure

        if machine_id not in telemetry_groups:
            skipped += 1
            continue

        controls = eligible_controls[machine_id]

        if len(controls) == 0:
            skipped += 1
            continue

        # Select a control from the same machine,
        # preferably within 30 days of the failure.

        distance = np.abs(
            controls - np.datetime64(failure_time)
        )

        nearby = controls[
            distance <= np.timedelta64(30, "D")
        ]

        pool = nearby if len(nearby) else controls

        control_time = pd.Timestamp(
            rng.choice(pool)
        )

        failure_row, failure_history = summarize_window(
            machine_id,
            failure_time,
            component,
            "pre_failure",
            pair_id
        )

        control_row, control_history = summarize_window(
            machine_id,
            control_time,
            component,
            "control",
            pair_id
        )

        if failure_row is None or control_row is None:
            skipped += 1
            continue

        summary_rows.extend([
            failure_row,
            control_row
        ])

        timeline_rows.extend([
            failure_history,
            control_history
        ])

        pair_id += 1

    if not summary_rows:
        raise RuntimeError(
            "No valid failure/control pairs were found."
        )

    windows = pd.DataFrame(summary_rows)

    timelines = pd.concat(
        timeline_rows,
        ignore_index=True
    )

    windows.to_csv(
        OUTPUT_DIR / "failure_control_windows.csv",
        index=False
    )

    timelines.to_csv(
        OUTPUT_DIR / "sensor_timelines.csv",
        index=False
    )

    print(f"Training failure events: {len(failures)}")
    print(f"Valid matched pairs: {pair_id}")
    print(f"Pre-failure windows: {pair_id}")
    print(f"Control windows: {pair_id}")
    print(f"Skipped failure events: {skipped}")

    print("\nValid failure windows by component:")

    print(
        windows.loc[
            windows["window_type"] == "pre_failure",
            "component"
        ].value_counts().sort_index()
    )

    return windows, timelines


# ============================================================
# 4. SENSOR-FAILURE ASSOCIATION ANALYSIS
# ============================================================

def sensor_failure_analysis(windows):

    print("\n" + "=" * 70)
    print("SENSOR-FAILURE ASSOCIATION")
    print("=" * 70)

    results = []

    for component in COMPONENTS:

        component_data = windows.loc[
            windows["component"] == component
        ]

        failure_data = component_data.loc[
            component_data["window_type"] == "pre_failure"
        ]

        control_data = component_data.loc[
            component_data["window_type"] == "control"
        ]

        if failure_data.empty or control_data.empty:
            continue

        for sensor in SENSORS:

            column = f"{sensor}_mean"

            failure_mean = failure_data[column].mean()
            control_mean = control_data[column].mean()

            difference = failure_mean - control_mean

            percentage_change = (
                100 * difference / control_mean
                if control_mean != 0
                else np.nan
            )

            # Descriptive standardized mean difference.
            # Positive means higher before failure.
            # Negative means lower before failure.

            pooled_std = np.sqrt(
                (
                    failure_data[column].var()
                    + control_data[column].var()
                ) / 2
            )

            effect_size = (
                difference / pooled_std
                if pooled_std > 0
                else np.nan
            )

            results.append({
                "component": component,
                "sensor": sensor,
                "failure_windows": len(failure_data),
                "control_windows": len(control_data),
                "pre_failure_mean": failure_mean,
                "control_mean": control_mean,
                "percentage_change": percentage_change,
                "standardized_difference": effect_size
            })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "sensor_failure_associations.csv",
        index=False
    )

    print(
        results_df.round(3).to_string(index=False)
    )

    matrix = results_df.pivot(
        index="component",
        columns="sensor",
        values="standardized_difference"
    ).reindex(
        index=COMPONENTS,
        columns=SENSORS
    )

    plt.figure(figsize=(10, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        cbar_kws={
            "label": "Standardized mean difference"
        }
    )

    plt.title(
        "Sensor Association with Component Failures",
        fontweight="bold"
    )

    plt.xlabel("Sensor")
    plt.ylabel("Failed component")

    save_figure("01_sensor_failure_heatmap.png")

    return results_df


# ============================================================
# 5. ERROR-FAILURE ASSOCIATION ANALYSIS
# ============================================================

def error_failure_analysis(windows):

    print("\n" + "=" * 70)
    print("ERROR-FAILURE ASSOCIATION")
    print("=" * 70)

    results = []

    for component in COMPONENTS:

        component_data = windows.loc[
            windows["component"] == component
        ]

        failure_data = component_data.loc[
            component_data["window_type"] == "pre_failure"
        ]

        control_data = component_data.loc[
            component_data["window_type"] == "control"
        ]

        if failure_data.empty or control_data.empty:
            continue

        for error_type in ERROR_TYPES:

            column = f"{error_type}_count"

            failure_occurrences = (
                failure_data[column] > 0
            ).sum()

            control_occurrences = (
                control_data[column] > 0
            ).sum()

            failure_rate = (
                failure_occurrences / len(failure_data)
            )

            control_rate = (
                control_occurrences / len(control_data)
            )

            # Difference in percentage points.

            rate_difference = (
                failure_rate - control_rate
            ) * 100

            # Smoothed occurrence ratio prevents
            # division by zero for rare errors.

            smoothed_failure_rate = (
                (failure_occurrences + 0.5)
                / (len(failure_data) + 1)
            )

            smoothed_control_rate = (
                (control_occurrences + 0.5)
                / (len(control_data) + 1)
            )

            occurrence_ratio = (
                smoothed_failure_rate
                / smoothed_control_rate
            )

            results.append({
                "component": component,
                "error_type": error_type,
                "failure_windows": len(failure_data),
                "control_windows": len(control_data),
                "pre_failure_occurrences": failure_occurrences,
                "control_occurrences": control_occurrences,
                "pre_failure_rate_pct": failure_rate * 100,
                "control_rate_pct": control_rate * 100,
                "difference_percentage_points": rate_difference,
                "smoothed_occurrence_ratio": occurrence_ratio
            })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "error_failure_associations.csv",
        index=False
    )

    print(
        results_df.round(3).to_string(index=False)
    )

    # Heatmap 1: occurrence before recorded failures.

    matrix = results_df.pivot(
        index="error_type",
        columns="component",
        values="pre_failure_rate_pct"
    ).reindex(
        index=ERROR_TYPES,
        columns=COMPONENTS
    )

    plt.figure(figsize=(10, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={"label": "Occurrence (%)"}
    )

    plt.title(
        "Errors During the 24 Hours Before Failure",
        fontweight="bold"
    )

    plt.xlabel("Failed component")
    plt.ylabel("Error category")

    save_figure("02_error_failure_frequency.png")

    # Heatmap 2: comparison against control windows.

    difference_matrix = results_df.pivot(
        index="error_type",
        columns="component",
        values="difference_percentage_points"
    ).reindex(
        index=ERROR_TYPES,
        columns=COMPONENTS
    )

    plt.figure(figsize=(10, 6))

    sns.heatmap(
        difference_matrix,
        annot=True,
        fmt=".1f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        cbar_kws={
            "label": "Difference in percentage points"
        }
    )

    plt.title(
        "Error Occurrence: Pre-Failure vs Control",
        fontweight="bold"
    )

    plt.xlabel("Failed component")
    plt.ylabel("Error category")

    save_figure("03_error_failure_association.png")

    return results_df


# ============================================================
# 6. TEMPORAL SENSOR PATTERNS
# ============================================================

def temporal_sensor_analysis(timelines):

    print("\n" + "=" * 70)
    print("TEMPORAL SENSOR PATTERN ANALYSIS")
    print("=" * 70)

    for component in COMPONENTS:

        component_data = timelines.loc[
            timelines["component"] == component
        ]

        if component_data.empty:
            continue

        averages = (
            component_data.groupby(
                [
                    "window_type",
                    "hours_before_event"
                ]
            )[SENSORS]
            .mean()
            .reset_index()
        )

        fig, axes = plt.subplots(
            4, 1,
            figsize=(12, 12),
            sharex=True
        )

        for sensor, ax in zip(SENSORS, axes):

            for window_type, color, label in [
                (
                    "pre_failure",
                    "firebrick",
                    "Pre-failure average"
                ),
                (
                    "control",
                    "steelblue",
                    "Control average"
                )
            ]:

                subset = averages.loc[
                    averages["window_type"] == window_type
                ]

                ax.plot(
                    subset["hours_before_event"],
                    subset[sensor],
                    color=color,
                    linewidth=2,
                    label=label
                )

            ax.axvline(
                0,
                linestyle="--",
                color="black",
                alpha=0.6
            )

            ax.set_ylabel(sensor)
            ax.legend(loc="best")
            ax.set_xlim(-48, 1)

        axes[-1].set_xlabel(
            "Hours before reference event"
        )

        fig.suptitle(
            f"48-Hour Sensor Patterns: {component}",
            fontsize=16,
            fontweight="bold"
        )

        save_figure(
            f"04_temporal_pattern_{component}.png"
        )

        averages.to_csv(
            OUTPUT_DIR
            / f"temporal_pattern_{component}.csv",
            index=False
        )


# ============================================================
# 7. MACHINE AGE ANALYSIS
# ============================================================

def machine_age_analysis(machines, failures):

    print("\n" + "=" * 70)
    print("MACHINE AGE AND FAILURE ANALYSIS")
    print("=" * 70)

    failure_counts = (
        failures.groupby("machineID")
        .size()
        .reset_index(name="failure_count")
    )

    machine_data = machines.merge(
        failure_counts,
        on="machineID",
        how="left"
    )

    machine_data["failure_count"] = (
        machine_data["failure_count"]
        .fillna(0)
        .astype(int)
    )

    pearson = machine_data["age"].corr(
        machine_data["failure_count"],
        method="pearson"
    )

    # Spearman correlation using ranks.

    spearman = machine_data["age"].rank().corr(
        machine_data["failure_count"].rank()
    )

    print(f"Pearson correlation: {pearson:.4f}")
    print(f"Spearman correlation: {spearman:.4f}")

    machine_data["age_group"] = pd.cut(
        machine_data["age"],
        bins=[-1, 5, 10, 15, np.inf],
        labels=["0-5", "6-10", "11-15", "16+"]
    )

    age_summary = (
        machine_data.groupby(
            "age_group",
            observed=True
        )
        .agg(
            machine_count=("machineID", "count"),
            total_failures=("failure_count", "sum"),
            mean_failures=("failure_count", "mean")
        )
        .reset_index()
    )

    print("\nFailure statistics by age group:")

    print(
        age_summary.round(3).to_string(index=False)
    )

    age_summary.to_csv(
        OUTPUT_DIR / "age_failure_summary.csv",
        index=False
    )

    model_summary = (
        machine_data.groupby("model")
        .agg(
            machine_count=("machineID", "count"),
            mean_age=("age", "mean"),
            total_failures=("failure_count", "sum"),
            mean_failures=("failure_count", "mean")
        )
        .reset_index()
    )

    print("\nFailure statistics by machine model:")

    print(
        model_summary.round(3).to_string(index=False)
    )

    model_summary.to_csv(
        OUTPUT_DIR / "model_failure_summary.csv",
        index=False
    )

    correlations = []

    for model, group in machine_data.groupby("model"):

        correlations.append({
            "model": model,
            "machine_count": len(group),
            "age_failure_pearson": group["age"].corr(
                group["failure_count"]
            )
        })

    pd.DataFrame(correlations).to_csv(
        OUTPUT_DIR / "age_correlation_by_model.csv",
        index=False
    )

    plt.figure(figsize=(9, 6))

    ax = sns.barplot(
        data=age_summary,
        x="age_group",
        y="mean_failures",
        color="steelblue"
    )

    ax.bar_label(
        ax.containers[0],
        fmt="%.2f"
    )

    plt.xlabel("Machine age group")
    plt.ylabel("Mean recorded failures per machine")

    plt.title(
        "Mean Failure Count by Machine Age",
        fontweight="bold"
    )

    save_figure("05_age_failure_analysis.png")

    return pearson, spearman


# ============================================================
# 8. GENERATE SUMMARY
# ============================================================

def generate_summary(
    sensor_results,
    error_results,
    pearson,
    spearman
):

    print("\n" + "=" * 70)
    print("FINAL FAILURE PATTERN SUMMARY")
    print("=" * 70)

    summary = []

    for component in COMPONENTS:

        sensor_subset = sensor_results.loc[
            sensor_results["component"] == component
        ].copy()

        error_subset = error_results.loc[
            error_results["component"] == component
        ].copy()

        if sensor_subset.empty or error_subset.empty:
            continue

        sensor_subset["absolute_difference"] = (
            sensor_subset["standardized_difference"]
            .abs()
        )

        valid_sensors = sensor_subset.dropna(
            subset=["absolute_difference"]
        )

        if valid_sensors.empty:
            continue

        strongest_sensor = valid_sensors.loc[
            valid_sensors["absolute_difference"].idxmax()
        ]

        strongest_error = error_subset.loc[
            error_subset[
                "difference_percentage_points"
            ].idxmax()
        ]

        associated_error = (
            strongest_error["error_type"]
            if strongest_error[
                "difference_percentage_points"
            ] > 0
            else "No positive association"
        )

        direction = (
            "Higher"
            if strongest_sensor[
                "standardized_difference"
            ] > 0
            else "Lower"
            if strongest_sensor[
                "standardized_difference"
            ] < 0
            else "No difference"
        )

        summary.append({
            "component": component,
            "strongest_sensor_signal": (
                strongest_sensor["sensor"]
            ),
            "sensor_direction": direction,
            "standardized_difference": (
                strongest_sensor["standardized_difference"]
            ),
            "sensor_percentage_change": (
                strongest_sensor["percentage_change"]
            ),
            "strongest_positive_error_association": (
                associated_error
            ),
            "error_rate_difference_pp": (
                strongest_error[
                    "difference_percentage_points"
                ]
            )
        })

    summary_df = pd.DataFrame(summary)

    print("\nComponent-level descriptive associations:")

    print(
        summary_df.round(3).to_string(index=False)
    )

    summary_df.to_csv(
        OUTPUT_DIR / "component_pattern_summary.csv",
        index=False
    )

    print("\nMachine age correlation:")
    print(f"Pearson: {pearson:.4f}")
    print(f"Spearman: {spearman:.4f}")

    print(
        "\nNOTE: These are descriptive statistical "
        "associations, not confirmed physical causes "
        "or validated predictions."
    )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("MaintAI - Failure Pattern Analysis")
    print("=" * 70)

    telemetry, errors, maintenance, failures, machines = (
        load_data()
    )

    train_end, validation_end = (
        create_temporal_split(telemetry)
    )

    # Restrict detailed exploratory analysis
    # to the training period.

    train_telemetry = telemetry.loc[
        telemetry["datetime"] < train_end
    ].copy()

    train_errors = errors.loc[
        errors["datetime"] < train_end
    ].copy()

    train_failures = failures.loc[
        failures["datetime"] < train_end
    ].copy()

    print("\nTraining-period data:")
    print(f"Telemetry rows: {len(train_telemetry):,}")
    print(f"Error events: {len(train_errors):,}")
    print(f"Failure events: {len(train_failures):,}")

    windows, timelines = extract_windows(
        train_telemetry,
        train_errors,
        train_failures,
        train_end
    )

    sensor_results = sensor_failure_analysis(
        windows
    )

    error_results = error_failure_analysis(
        windows
    )

    temporal_sensor_analysis(
        timelines
    )

    pearson, spearman = machine_age_analysis(
        machines,
        train_failures
    )

    generate_summary(
        sensor_results,
        error_results,
        pearson,
        spearman
    )

    print("\n" + "=" * 70)
    print("FAILURE PATTERN ANALYSIS COMPLETED")
    print(f"Results saved in: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
