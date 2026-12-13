
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve,
    ConfusionMatrixDisplay
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

TRAINING_DIR = DATA_DIR / "training"

TRAINED_DIR = (
    PROJECT_ROOT / "models" / "trained"
)

ABLATION_DIR = (
    PROJECT_ROOT / "models" / "ablation"
)

RESULT_DIR = (
    PROJECT_ROOT / "results" / "final_evaluation"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

COMPONENTS = [
    "comp1",
    "comp2",
    "comp3",
    "comp4"
]

EXPERIMENTS = [
    "A_full",
    "B_no_errors",
    "C_sensors_only"
]

PREDICTION_HORIZON = 24

HORIZON = pd.Timedelta(
    hours=PREDICTION_HORIZON
)


# ============================================================
# 1. LOAD TEST DATASET
# ============================================================

def load_test_data():

    print("\nLoading reserved test dataset...")

    with open(
        TRAINING_DIR / "model_schema.json",
        "r"
    ) as file:

        schema = json.load(file)

    test = pd.read_parquet(
        TRAINING_DIR / "test.parquet"
    )

    failures = pd.read_parquet(
        DATA_DIR / "failures.parquet"
    )

    feature_columns = schema["input_features"]
    target_columns = schema["target_columns"]

    required_columns = (
        ["datetime", "machineID"]
        + feature_columns
        + target_columns
    )

    if not set(required_columns).issubset(
        test.columns
    ):

        raise ValueError(
            "Test dataset schema mismatch."
        )

    if len(feature_columns) != 97:

        raise ValueError(
            "Expected 97 input features."
        )

    if schema["prediction_horizon_hours"] != 24:

        raise ValueError(
            "Unexpected prediction horizon."
        )

    test["datetime"] = pd.to_datetime(
        test["datetime"]
    )

    failures["datetime"] = pd.to_datetime(
        failures["datetime"]
    )

    test = test.sort_values(
        ["machineID", "datetime"]
    ).reset_index(drop=True)

    if test.duplicated(
        ["machineID", "datetime"]
    ).any():

        raise ValueError(
            "Duplicate machine-time keys."
        )

    if test[required_columns].isna().any().any():

        raise ValueError(
            "Missing values in test dataset."
        )

    print(f"Test records: {len(test):,}")

    print(f"Input features: {len(feature_columns)}")

    print(
        f"Test start: {test['datetime'].min()}"
    )

    print(
        f"Test end: {test['datetime'].max()}"
    )

    print(
        "No model training or threshold tuning "
        "will be performed."
    )

    return test, failures, schema


# ============================================================
# 2. LOAD SAVED MODEL
# ============================================================

def load_model(
    experiment,
    component
):

    if experiment == "A_full":

        model_path = (
            TRAINED_DIR
            / f"random_forest_{component}.joblib"
        )

    else:

        model_path = (
            ABLATION_DIR
            / f"{experiment}_{component}.joblib"
        )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Missing model: {model_path}"
        )

    bundle = joblib.load(model_path)

    if bundle["component"] != component:

        raise ValueError(
            "Model component mismatch."
        )

    if bundle["prediction_horizon_hours"] != 24:

        raise ValueError(
            "Model prediction horizon mismatch."
        )

    model = bundle["model"]

    features = bundle["feature_columns"]

    threshold = float(
        bundle["threshold"]
    )

    forbidden = [
        "datetime",
        "machineID"
    ]

    forbidden.extend(
        f"target_{c}" for c in COMPONENTS
    )

    if set(features).intersection(forbidden):

        raise ValueError(
            "Forbidden columns in model inputs."
        )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Invalid classification threshold."
        )

    expected_feature_counts = {
        "A_full": 97,
        "B_no_errors": 77,
        "C_sensors_only": 64
    }

    if len(features) != expected_feature_counts[
        experiment
    ]:

        raise ValueError(
            "Unexpected model feature count."
        )

    # Disable unnecessary parallel progress messages.

    model.set_params(verbose=0)

    return model, features, threshold


# ============================================================
# 3. CALCULATE HOUR-LEVEL METRICS
# ============================================================

def calculate_metrics(
    y_true,
    scores,
    threshold
):

    predictions = (
        scores >= threshold
    ).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(
                y_true,
                predictions
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_true,
                scores
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true,
                scores
            )
        ),

        "true_positives": int(tp),

        "true_negatives": int(tn),

        "false_positives": int(fp),

        "false_negatives": int(fn),

        "false_positive_rate": float(
            fp / (fp + tn)
            if (fp + tn) > 0 else 0
        ),

        "false_positive_hours_per_1000": float(
            fp / len(y_true) * 1000
        ),

        "positive_prevalence": float(
            np.mean(y_true)
        )
    }

    return metrics, predictions


# ============================================================
# 4. GROUP REPEATED WARNINGS INTO ALERT EPISODES
# ============================================================

def analyze_alert_episodes(
    prediction_data
):

    total_episodes = 0

    false_only_episodes = 0

    episodes_with_correct_warning = 0

    for machine_id, group in prediction_data.groupby(
        "machineID"
    ):

        alerts = group.loc[
            group["prediction"] == 1
        ].sort_values("datetime").copy()

        if alerts.empty:
            continue

        gaps = alerts["datetime"].diff()

        # Consecutive hourly warnings for the same
        # component are treated as one alert episode.

        alerts["episode_id"] = (
            gaps.ne(pd.Timedelta(hours=1))
            .cumsum()
        )

        for _, episode in alerts.groupby(
            "episode_id"
        ):

            total_episodes += 1

            if (episode["actual"] == 1).any():

                episodes_with_correct_warning += 1

            else:

                false_only_episodes += 1

    return {
        "alert_episodes": total_episodes,

        "false_only_alert_episodes":
            false_only_episodes,

        "episodes_with_correct_warning":
            episodes_with_correct_warning
    }


# ============================================================
# 5. FAILURE-EVENT DETECTION AND WARNING LEAD TIME
# ============================================================

def analyze_failure_events(
    experiment,
    component,
    prediction_data,
    failures
):

    component_failures = failures.loc[
        failures["failure"] == component
    ].copy()

    prediction_groups = {
        machine_id: group.sort_values("datetime")

        for machine_id, group
        in prediction_data.groupby("machineID")
    }

    event_results = []

    for event in component_failures.itertuples(
        index=False
    ):

        machine_id = event.machineID

        failure_time = event.datetime

        machine_predictions = prediction_groups.get(
            machine_id
        )

        if machine_predictions is None:

            continue

        window_start = failure_time - HORIZON

        window_end = (
            failure_time - pd.Timedelta(hours=1)
        )

        # Extract the 24 hourly observations
        # strictly preceding this failure event.

        window = machine_predictions.loc[
            (
                machine_predictions["datetime"]
                >= window_start
            )
            & (
                machine_predictions["datetime"]
                <= window_end
            )
        ].copy()

        # Only evaluate events with a complete
        # 24-hour warning opportunity in the test set.

        expected_times = pd.date_range(
            start=window_start,
            periods=PREDICTION_HORIZON,
            freq="h"
        )

        actual_times = pd.DatetimeIndex(
            window["datetime"]
        )

        if not actual_times.equals(expected_times):

            continue

        warnings = window.loc[
            window["prediction"] == 1
        ]

        detected = not warnings.empty

        first_warning = None

        lead_time = None

        if detected:

            first_warning = (
                warnings["datetime"].min()
            )

            lead_time = (
                failure_time - first_warning
            ).total_seconds() / 3600

        event_results.append({
            "experiment": experiment,

            "component": component,

            "machineID": int(machine_id),

            "failure_time": failure_time,

            "detected": int(detected),

            "first_warning": first_warning,

            "warning_lead_time_hours": lead_time,

            "positive_warning_hours": int(
                len(warnings)
            ),

            "maximum_risk_score": float(
                window["risk_score"].max()
            )
        })

    event_columns = [
        "experiment",
        "component",
        "machineID",
        "failure_time",
        "detected",
        "first_warning",
        "warning_lead_time_hours",
        "positive_warning_hours",
        "maximum_risk_score"
    ]

    event_df = pd.DataFrame(
        event_results,
        columns=event_columns
    )

    event_df.to_csv(
        RESULT_DIR
        / f"{experiment}_{component}_failure_events.csv",
        index=False
    )

    eligible_events = len(event_df)

    detected_events = int(
        event_df["detected"].sum()
    )

    missed_events = (
        eligible_events - detected_events
    )

    detected = event_df.loc[
        event_df["detected"] == 1
    ]

    lead_times = detected[
        "warning_lead_time_hours"
    ].dropna()

    return {
        "eligible_failure_events":
            eligible_events,

        "detected_failure_events":
            detected_events,

        "missed_failure_events":
            missed_events,

        "event_detection_rate": (
            float(detected_events / eligible_events)
            if eligible_events > 0 else None
        ),

        "mean_warning_lead_time_hours": (
            float(lead_times.mean())
            if len(lead_times) else None
        ),

        "median_warning_lead_time_hours": (
            float(lead_times.median())
            if len(lead_times) else None
        ),

        "minimum_warning_lead_time_hours": (
            float(lead_times.min())
            if len(lead_times) else None
        ),

        "maximum_warning_lead_time_hours": (
            float(lead_times.max())
            if len(lead_times) else None
        ),

        "events_detected_at_least_12h_early": int(
            (lead_times >= 12).sum()
        ),

        "events_detected_at_least_6h_early": int(
            (lead_times >= 6).sum()
        )
    }


# ============================================================
# 6. SAVE CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    experiment,
    component,
    y_true,
    predictions
):

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        predictions,
        labels=[0, 1],
        display_labels=[
            "No upcoming failure",
            "Upcoming failure"
        ],
        cmap="Blues",
        values_format="d",
        colorbar=False,
        ax=ax
    )

    ax.set_title(
        f"{experiment} - {component} - Test"
    )

    fig.tight_layout()

    fig.savefig(
        RESULT_DIR
        / f"{experiment}_{component}_confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 7. EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    experiment,
    component,
    test,
    failures
):

    print("\n" + "=" * 70)

    print(
        f"EVALUATING: {experiment} | {component}",
        flush=True
    )

    print("=" * 70)

    model, features, threshold = load_model(
        experiment,
        component
    )

    X_test = test[features].astype(
        np.float32
    )

    y_test = test[
        f"target_{component}"
    ].to_numpy()

    positive_index = list(
        model.classes_
    ).index(1)

    start = time.perf_counter()

    scores = model.predict_proba(
        X_test
    )[:, positive_index]

    inference_seconds = (
        time.perf_counter() - start
    )

    metrics, predictions = calculate_metrics(
        y_test,
        scores,
        threshold
    )

    prediction_data = test[
        ["machineID", "datetime"]
    ].copy()

    prediction_data["actual"] = y_test

    prediction_data["prediction"] = predictions

    prediction_data["risk_score"] = scores

    prediction_data.to_parquet(
        RESULT_DIR
        / f"{experiment}_{component}_predictions.parquet",
        index=False
    )

    event_metrics = analyze_failure_events(
        experiment,
        component,
        prediction_data,
        failures
    )

    alert_metrics = analyze_alert_episodes(
        prediction_data
    )

    metrics.update(event_metrics)

    metrics.update(alert_metrics)

    metrics["experiment"] = experiment

    metrics["component"] = component

    metrics["feature_count"] = len(features)

    metrics["inference_seconds"] = float(
        inference_seconds
    )

    print(f"Features: {len(features)}")

    print(f"Saved threshold: {threshold:.4f}")

    print("\nHour-level evaluation:")

    for name in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "roc_auc"
    ]:

        print(
            f"{name}: {metrics[name]:.4f}"
        )

    print(
        f"False positives: "
        f"{metrics['false_positives']:,}"
    )

    print(
        f"False negatives: "
        f"{metrics['false_negatives']:,}"
    )

    print("\nFailure-event evaluation:")

    print(
        f"Eligible failure events: "
        f"{metrics['eligible_failure_events']}"
    )

    print(
        f"Detected failure events: "
        f"{metrics['detected_failure_events']}"
    )

    print(
        f"Missed failure events: "
        f"{metrics['missed_failure_events']}"
    )

    detection_rate = metrics[
        "event_detection_rate"
    ]

    if detection_rate is not None:

        print(
            f"Event detection rate: "
            f"{detection_rate * 100:.2f}%"
        )

    lead_time = metrics[
        "mean_warning_lead_time_hours"
    ]

    if lead_time is not None:

        print(
            f"Mean warning lead time: "
            f"{lead_time:.2f} hours"
        )

    median_lead = metrics[
        "median_warning_lead_time_hours"
    ]

    if median_lead is not None:

        print(
            f"Median warning lead time: "
            f"{median_lead:.2f} hours"
        )

    print(
        f"Alert episodes: "
        f"{metrics['alert_episodes']}"
    )

    print(
        f"False-only alert episodes: "
        f"{metrics['false_only_alert_episodes']}"
    )

    save_confusion_matrix(
        experiment,
        component,
        y_test,
        predictions
    )

    with open(
        RESULT_DIR
        / f"{experiment}_{component}_test_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    precision, recall, _ = (
        precision_recall_curve(
            y_test,
            scores
        )
    )

    curve_data = {
        "precision": precision,

        "recall": recall,

        "average_precision":
            metrics["average_precision"],

        "positive_prevalence":
            metrics["positive_prevalence"]
    }

    return metrics, curve_data


# ============================================================
# 8. CREATE COMPARISON PLOTS
# ============================================================

def create_comparison_plots(results):

    plot_metrics = [
        ("f1", "Test F1-Score"),

        (
            "average_precision",
            "Test Average Precision"
        ),

        (
            "event_detection_rate",
            "Failure Event Detection Rate"
        ),

        (
            "mean_warning_lead_time_hours",
            "Mean Warning Lead Time (Hours)"
        ),

        (
            "false_only_alert_episodes",
            "False-Only Alert Episodes"
        )
    ]

    for metric, title in plot_metrics:

        comparison = results.pivot(
            index="component",
            columns="experiment",
            values=metric
        ).reindex(
            index=COMPONENTS,
            columns=EXPERIMENTS
        )

        ax = comparison.plot(
            kind="bar",
            figsize=(12, 6),
            width=0.75
        )

        ax.set_title(
            title,
            fontweight="bold"
        )

        ax.set_xlabel("Component")

        ax.set_ylabel(title)

        ax.tick_params(
            axis="x",
            rotation=0
        )

        if metric in [
            "f1",
            "average_precision",
            "event_detection_rate"
        ]:

            ax.set_ylim(0, 1.12)

        elif metric == (
            "mean_warning_lead_time_hours"
        ):

            ax.set_ylim(0, 27)

        ax.legend(
            title="Experiment"
        )

        for container in ax.containers:

            ax.bar_label(
                container,
                fmt="%.2f",
                fontsize=8,
                padding=3
            )

        plt.tight_layout()

        output_path = (
            RESULT_DIR
            / f"test_{metric}_comparison.png"
        )

        plt.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {output_path.name}")


# ============================================================
# 9. PRECISION-RECALL COMPARISON
# ============================================================

def plot_precision_recall_curves(curves):

    for component in COMPONENTS:

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        for experiment in EXPERIMENTS:

            curve = curves[
                (experiment, component)
            ]

            ap = curve["average_precision"]

            ax.plot(
                curve["recall"],
                curve["precision"],
                linewidth=2,
                label=f"{experiment} (AP={ap:.3f})"
            )

        prevalence = curves[
            ("A_full", component)
        ]["positive_prevalence"]

        ax.axhline(
            prevalence,
            linestyle="--",
            color="gray",
            label="Random ranking baseline"
        )

        ax.set_xlabel("Recall")

        ax.set_ylabel("Precision")

        ax.set_title(
            f"{component} - Test Precision-Recall"
        )

        ax.set_xlim(0, 1.02)

        ax.set_ylim(0, 1.02)

        ax.legend()

        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(
            RESULT_DIR
            / f"{component}_test_precision_recall.png",
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)


# ============================================================
# 10. SAVE FINAL RESULTS
# ============================================================

def save_final_results(
    results,
    curves
):

    results = pd.DataFrame(results)

    results.to_csv(
        RESULT_DIR
        / "final_test_results.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("FINAL TEST RESULTS")
    print("=" * 70)

    display_columns = [
        "experiment",
        "component",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "false_positives",
        "false_negatives"
    ]

    print(
        results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("FAILURE-EVENT DETECTION RESULTS")
    print("=" * 70)

    event_columns = [
        "experiment",
        "component",
        "eligible_failure_events",
        "detected_failure_events",
        "missed_failure_events",
        "event_detection_rate",
        "mean_warning_lead_time_hours",
        "median_warning_lead_time_hours",
        "false_only_alert_episodes"
    ]

    print(
        results[event_columns]
        .round(4)
        .to_string(index=False)
    )

    results[event_columns].to_csv(
        RESULT_DIR
        / "failure_event_summary.csv",
        index=False
    )

    summary = (
        results.groupby("experiment")
        .agg(
            feature_count=(
                "feature_count", "first"
            ),

            macro_precision=(
                "precision", "mean"
            ),

            macro_recall=(
                "recall", "mean"
            ),

            macro_f1=(
                "f1", "mean"
            ),

            macro_average_precision=(
                "average_precision", "mean"
            ),

            total_false_positives=(
                "false_positives", "sum"
            ),

            total_false_negatives=(
                "false_negatives", "sum"
            ),

            total_eligible_events=(
                "eligible_failure_events", "sum"
            ),

            total_detected_events=(
                "detected_failure_events", "sum"
            ),

            total_missed_events=(
                "missed_failure_events", "sum"
            ),

            total_alert_episodes=(
                "alert_episodes", "sum"
            ),

            total_false_only_episodes=(
                "false_only_alert_episodes", "sum"
            )
        )
        .reset_index()
    )

    summary["overall_event_detection_rate"] = (
        summary["total_detected_events"]
        / summary["total_eligible_events"]
        .replace(0, np.nan)
    )

    summary.to_csv(
        RESULT_DIR
        / "final_experiment_summary.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("FINAL EXPERIMENT COMPARISON")
    print("=" * 70)

    print(
        summary.round(4)
        .to_string(index=False)
    )

    create_comparison_plots(results)

    plot_precision_recall_curves(curves)

    # Export validation-selected thresholds
    # without changing any model configuration.

    report = {
        "status": "COMPLETED",

        "models_evaluated": len(results),

        "experiments": EXPERIMENTS,

        "evaluation_dataset": "test",

        "prediction_horizon_hours": 24,

        "models_retrained": False,

        "thresholds_modified": False,

        "score_calibration": False,

        "event_detection_definition": (
            "At least one positive prediction "
            "during a fully observed 24-hour "
            "pre-failure window."
        ),

        "warning_lead_time_definition": (
            "Hours from earliest positive prediction "
            "within the 24-hour pre-failure window "
            "to the recorded failure."
        ),

        "alert_episode_definition": (
            "Consecutive hourly positive predictions "
            "for the same machine and component."
        )
    }

    with open(
        RESULT_DIR / "final_evaluation_report.json",
        "w"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)

    print(
        "MaintAI - Final Model Evaluation"
    )

    print("=" * 70)

    start = time.perf_counter()

    test, failures, schema = load_test_data()

    results = []

    curves = {}

    for experiment in EXPERIMENTS:

        for component in COMPONENTS:

            metrics, curve_data = evaluate_model(
                experiment,
                component,
                test,
                failures
            )

            results.append(metrics)

            curves[
                (experiment, component)
            ] = curve_data

    save_final_results(
        results,
        curves
    )

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 70)

    print(
        "FINAL MODEL EVALUATION "
        "COMPLETED SUCCESSFULLY"
    )

    print("=" * 70)

    print(
        f"Total evaluation time: "
        f"{elapsed:.2f} seconds"
    )

    print(
        f"Results saved in: {RESULT_DIR}"
    )

    print("\nAll 12 models evaluated.")

    print(
        "No models retrained."
    )

    print(
        "No classification thresholds modified."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
