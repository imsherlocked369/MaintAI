
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "results" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SENSORS = ["volt", "rotate", "pressure", "vibration"]

sns.set_theme(style="whitegrid", context="notebook")

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 200


# ============================================================
# LOAD DATASETS
# ============================================================

def load_datasets():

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

    return telemetry, errors, maintenance, failures, machines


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
# 1. DATA QUALITY ANALYSIS
# ============================================================

def data_quality_analysis(datasets):

    print("\n" + "=" * 70)
    print("DATA QUALITY ANALYSIS")
    print("=" * 70)

    summary = []

    for name, df in datasets.items():

        invalid_timestamps = (
            df["datetime"].isna().sum()
            if "datetime" in df.columns else 0
        )

        summary.append({
            "dataset": name,
            "rows": len(df),
            "columns": len(df.columns),
            "missing_values": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "invalid_timestamps": int(invalid_timestamps),
            "unique_machines": df["machineID"].nunique()
        })

    quality_df = pd.DataFrame(summary)

    print(quality_df.to_string(index=False))

    quality_df.to_csv(
        OUTPUT_DIR / "data_quality_summary.csv",
        index=False
    )


# ============================================================
# 2. SENSOR DISTRIBUTIONS
# ============================================================

def sensor_distributions(telemetry):

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for sensor, ax in zip(SENSORS, axes.flatten()):

        sns.histplot(
            telemetry[sensor],
            bins=50,
            kde=True,
            ax=ax,
            color="steelblue"
        )

        ax.set_title(f"Distribution of {sensor}")
        ax.set_xlabel(sensor)
        ax.set_ylabel("Frequency")

    fig.suptitle(
        "Industrial Sensor Distributions",
        fontsize=16,
        fontweight="bold"
    )

    save_figure("01_sensor_distributions.png")

    telemetry[SENSORS].describe().to_csv(
        OUTPUT_DIR / "sensor_statistics.csv"
    )


# ============================================================
# 3. SENSOR CORRELATION
# ============================================================

def sensor_correlation(telemetry):

    correlation = telemetry[SENSORS].corr()

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".3f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True
    )

    plt.title(
        "Sensor Correlation Matrix",
        fontweight="bold"
    )

    save_figure("02_sensor_correlation.png")

    correlation.to_csv(
        OUTPUT_DIR / "sensor_correlation.csv"
    )


# ============================================================
# 4. COMPONENT FAILURE DISTRIBUTION
# ============================================================

def component_failures(failures):

    counts = failures["failure"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))

    ax = sns.barplot(
        x=counts.index,
        y=counts.values,
        color="indianred"
    )

    ax.bar_label(ax.containers[0])

    plt.xlabel("Component")
    plt.ylabel("Number of failures")
    plt.title(
        "Failure Distribution by Component",
        fontweight="bold"
    )

    save_figure("03_component_failures.png")

    print("\nFailures by component:")
    print(counts)


# ============================================================
# 5. MACHINE FAILURE DISTRIBUTION
# ============================================================

def machine_failures(failures, machines):

    counts = failures.groupby("machineID").size()

    counts = counts.reindex(
        machines["machineID"],
        fill_value=0
    ).sort_values(ascending=False)

    top_machines = counts.head(15)

    plt.figure(figsize=(12, 6))

    ax = sns.barplot(
        x=top_machines.index.astype(str),
        y=top_machines.values,
        color="indianred"
    )

    ax.bar_label(ax.containers[0])

    plt.xlabel("Machine ID")
    plt.ylabel("Number of failures")
    plt.title(
        "Top 15 Machines by Recorded Failures",
        fontweight="bold"
    )

    save_figure("04_machine_failures.png")

    counts.rename("failure_count").to_csv(
        OUTPUT_DIR / "machine_failure_counts.csv"
    )

    print("\nMachines without recorded failures:")
    print(counts[counts == 0].index.tolist())


# ============================================================
# 6. MONTHLY FAILURE DISTRIBUTION
# ============================================================

def monthly_failures(failures):

    monthly = (
        failures
        .set_index("datetime")
        .resample("MS")
        .size()
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        monthly.index,
        monthly.values,
        marker="o",
        linewidth=2,
        color="firebrick"
    )

    plt.xlabel("Month")
    plt.ylabel("Number of failures")
    plt.title(
        "Monthly Equipment Failures",
        fontweight="bold"
    )

    plt.xticks(rotation=45)

    save_figure("05_monthly_failures.png")


# ============================================================
# 7. ERROR DISTRIBUTION
# ============================================================

def error_distribution(errors):

    counts = errors["errorID"].value_counts().sort_index()

    plt.figure(figsize=(9, 5))

    ax = sns.barplot(
        x=counts.index,
        y=counts.values,
        color="darkorange"
    )

    ax.bar_label(ax.containers[0])

    plt.xlabel("Error type")
    plt.ylabel("Number of events")
    plt.title(
        "Machine Error Distribution",
        fontweight="bold"
    )

    save_figure("06_error_distribution.png")

    print("\nError distribution:")
    print(counts)


# ============================================================
# 8. MAINTENANCE DISTRIBUTION
# ============================================================

def maintenance_distribution(maintenance):

    counts = maintenance["comp"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))

    ax = sns.barplot(
        x=counts.index,
        y=counts.values,
        color="seagreen"
    )

    ax.bar_label(ax.containers[0])

    plt.xlabel("Component")
    plt.ylabel("Replacement records")
    plt.title(
        "Historical Component Replacements",
        fontweight="bold"
    )

    save_figure("07_maintenance_distribution.png")


# ============================================================
# 9. MACHINE AGE AND FAILURES
# ============================================================

def machine_age_analysis(machines, failures):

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

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=machine_data,
        x="age",
        y="failure_count",
        hue="model",
        s=75
    )

    plt.xlabel("Machine age")
    plt.ylabel("Recorded failures")
    plt.title(
        "Machine Age versus Failure Count",
        fontweight="bold"
    )

    save_figure("08_age_vs_failures.png")

    machine_data.to_csv(
        OUTPUT_DIR / "machine_age_analysis.csv",
        index=False
    )


# ============================================================
# 10. TELEMETRY COVERAGE
# ============================================================

def telemetry_coverage(telemetry, machines):

    duplicate_keys = telemetry.duplicated(
        subset=["machineID", "datetime"]
    ).sum()

    time_differences = (
        telemetry.groupby("machineID")["datetime"]
        .diff()
        .dropna()
    )

    irregular_intervals = (
        time_differences != pd.Timedelta(hours=1)
    ).sum()

    unknown_machines = (
        set(telemetry["machineID"])
        - set(machines["machineID"])
    )

    print("\nTelemetry coverage:")
    print(f"Duplicate machine-time keys: {duplicate_keys}")
    print(f"Non-hourly intervals: {irregular_intervals}")
    print(f"Unknown machine IDs: {sorted(unknown_machines)}")

    coverage = (
        telemetry.groupby("machineID")
        .agg(
            records=("datetime", "size"),
            start=("datetime", "min"),
            end=("datetime", "max")
        )
    )

    coverage.to_csv(
        OUTPUT_DIR / "telemetry_coverage.csv"
    )


# ============================================================
# 11. SENSOR BEHAVIOUR BEFORE FAILURE
# ============================================================

def pre_failure_analysis(telemetry, failures):

    # Select one recorded failure with sufficient
    # historical telemetry for visualization.

    for failure in failures.itertuples(index=False):

        machine_id = failure.machineID
        failure_time = failure.datetime

        start_time = failure_time - pd.Timedelta(hours=48)

        history = telemetry.loc[
            (telemetry["machineID"] == machine_id)
            & (telemetry["datetime"] >= start_time)
            & (telemetry["datetime"] < failure_time)
        ].copy()

        if len(history) >= 48:
            break

    else:
        print("No suitable pre-failure window found.")
        return

    history["hours_before_failure"] = (
        history["datetime"] - failure_time
    ).dt.total_seconds() / 3600

    fig, axes = plt.subplots(
        4, 1,
        figsize=(13, 11),
        sharex=True
    )

    for sensor, ax in zip(SENSORS, axes):

        ax.plot(
            history["hours_before_failure"],
            history[sensor],
            linewidth=1.5,
            color="steelblue"
        )

        ax.axvline(
            0,
            color="red",
            linestyle="--",
            label="Recorded failure"
        )

        ax.set_ylabel(sensor)
        ax.legend(loc="upper left")
        ax.set_xlim(-48, 1)

    axes[-1].set_xlabel("Hours relative to failure")

    fig.suptitle(
        f"48 Hours Before Failure - Machine {machine_id}\n"
        f"Recorded component: {failure.failure}",
        fontsize=15,
        fontweight="bold"
    )

    save_figure("09_pre_failure_sensor_analysis.png")

    history.to_csv(
        OUTPUT_DIR / "example_pre_failure_window.csv",
        index=False
    )

    print("\nSelected failure case:")
    print(f"Machine ID: {machine_id}")
    print(f"Component: {failure.failure}")
    print(f"Failure time: {failure_time}")
    print(f"Historical measurements: {len(history)}")


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("MaintAI - Exploratory Data Analysis")
    print("=" * 70)

    telemetry, errors, maintenance, failures, machines = (
        load_datasets()
    )

    datasets = {
        "Telemetry": telemetry,
        "Errors": errors,
        "Maintenance": maintenance,
        "Failures": failures,
        "Machines": machines
    }

    data_quality_analysis(datasets)
    sensor_distributions(telemetry)
    sensor_correlation(telemetry)
    component_failures(failures)
    machine_failures(failures, machines)
    monthly_failures(failures)
    error_distribution(errors)
    maintenance_distribution(maintenance)
    machine_age_analysis(machines, failures)
    telemetry_coverage(telemetry, machines)
    pre_failure_analysis(telemetry, failures)

    print("\n" + "=" * 70)
    print("EDA COMPLETED SUCCESSFULLY")
    print(f"Results saved in: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
