
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "training"
)

TRAINED_DIR = (
    PROJECT_ROOT / "models" / "trained"
)

ABLATION_MODEL_DIR = (
    PROJECT_ROOT / "models" / "ablation"
)

RESULT_DIR = (
    PROJECT_ROOT / "results" / "ablation_study"
)

ABLATION_MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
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

SENSORS = [
    "volt",
    "rotate",
    "pressure",
    "vibration"
]

RANDOM_SEED = 42


# ============================================================
# 1. LOAD DATASETS AND MODEL CONFIGURATION
# ============================================================

def load_data():

    print("\nLoading model configuration...")

    with open(
        DATA_DIR / "model_schema.json",
        "r"
    ) as file:

        schema = json.load(file)

    with open(
        TRAINED_DIR / "model_registry.json",
        "r"
    ) as file:

        registry = json.load(file)

    feature_columns = schema["input_features"]
    target_columns = schema["target_columns"]

    rf_params = registry["hyperparameters"]

    if len(feature_columns) != 97:

        raise ValueError(
            "Expected 97 input features."
        )

    if len(set(feature_columns)) != 97:

        raise ValueError(
            "Duplicate feature names detected."
        )

    if set(feature_columns).intersection(
        target_columns + ["datetime", "machineID"]
    ):

        raise ValueError(
            "Invalid input feature schema."
        )

    if schema["prediction_horizon_hours"] != 24:

        raise ValueError(
            "Unexpected prediction horizon."
        )

    if registry["feature_columns"] != feature_columns:

        raise ValueError(
            "Model registry feature schema mismatch."
        )

    print("Loading training dataset...")

    train = pd.read_parquet(
        DATA_DIR / "train.parquet",
        columns=feature_columns + target_columns
    )

    print("Loading validation dataset...")

    validation = pd.read_parquet(
        DATA_DIR / "validation.parquet",
        columns=feature_columns + target_columns
    )

    print(f"Training records: {len(train):,}")

    print(
        f"Validation records: {len(validation):,}"
    )

    print(f"Input features: {len(feature_columns)}")

    print(
        "Test dataset intentionally not loaded."
    )

    return (
        train,
        validation,
        feature_columns,
        rf_params
    )


# ============================================================
# 2. DEFINE FEATURE GROUPS
# ============================================================

def create_feature_groups(feature_columns):

    # Experiment A:
    # All available features.

    full_features = feature_columns.copy()

    # Experiment B:
    # Remove all error-count features.

    no_error_features = [
        feature
        for feature in feature_columns
        if not feature.startswith("error")
    ]

    # Experiment C:
    # Retain only sensor measurements and
    # engineered historical sensor features.

    sensor_features = [
        feature
        for feature in feature_columns
        if any(
            feature == sensor
            or feature.startswith(sensor + "_")
            for sensor in SENSORS
        )
    ]

    experiments = {
        "A_full": full_features,
        "B_no_errors": no_error_features,
        "C_sensors_only": sensor_features
    }

    expected_counts = {
        "A_full": 97,
        "B_no_errors": 77,
        "C_sensors_only": 64
    }

    print("\n" + "=" * 70)
    print("EXPERIMENTAL FEATURE GROUPS")
    print("=" * 70)

    for name, features in experiments.items():

        actual_count = len(features)

        if actual_count != expected_counts[name]:

            raise ValueError(
                f"{name}: Expected "
                f"{expected_counts[name]} features, "
                f"found {actual_count}."
            )

        print(f"{name}: {actual_count} features")

    with open(
        RESULT_DIR / "feature_groups.json",
        "w"
    ) as file:

        json.dump(
            experiments,
            file,
            indent=4
        )

    return experiments


# ============================================================
# 3. SELECT VALIDATION THRESHOLD
# ============================================================

def select_threshold(y_true, scores):

    precision, recall, thresholds = (
        precision_recall_curve(
            y_true,
            scores
        )
    )

    if len(thresholds) == 0:

        raise ValueError(
            "No valid classification thresholds."
        )

    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall

    f1_values = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0
    )

    best_index = int(
        np.argmax(f1_values)
    )

    return float(
        thresholds[best_index]
    )


# ============================================================
# 4. CALCULATE EVALUATION METRICS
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

        "positive_prevalence": float(
            np.mean(y_true)
        )
    }

    return metrics


# ============================================================
# 5. SAVE FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    experiment,
    component,
    model,
    features
):

    importance = pd.DataFrame({
        "feature": features,
        "importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    importance.to_csv(
        RESULT_DIR
        / f"{experiment}_{component}_importance.csv",
        index=False
    )

    print("\nTop five important features:")

    print(
        importance.head(5)
        .round(5)
        .to_string(index=False)
    )


# ============================================================
# 6. RUN ONE MODEL EXPERIMENT
# ============================================================

def run_experiment(
    experiment,
    component,
    features,
    X_train,
    X_validation,
    train_labels,
    validation_labels,
    rf_params
):

    print("\n" + "=" * 70)

    print(
        f"EXPERIMENT: {experiment} | {component}",
        flush=True
    )

    print("=" * 70)

    print(f"Input features: {len(features)}")

    print(
        f"Positive training observations: "
        f"{train_labels.sum():,}"
    )

    if set(np.unique(train_labels)) != {0, 1}:

        raise ValueError(
            "Training labels must contain both classes."
        )

    if set(np.unique(validation_labels)) != {0, 1}:

        raise ValueError(
            "Validation labels must contain both classes."
        )

    if experiment == "A_full":

        # Reuse the previously trained model.
        # No need to train the full model again.

        model_path = (
            TRAINED_DIR
            / f"random_forest_{component}.joblib"
        )

        print(
            "Loading previously trained model..."
        )

        bundle = joblib.load(model_path)

        model = bundle["model"]

        if bundle["feature_columns"] != features:

            raise ValueError(
                "Saved model feature schema mismatch."
            )

        if bundle["component"] != component:

            raise ValueError(
                "Saved model component mismatch."
            )

        if bundle["prediction_horizon_hours"] != 24:

            raise ValueError(
                "Saved model horizon mismatch."
            )

        threshold = float(
            bundle["threshold"]
        )

        training_seconds = None

    else:

        # Train new Random Forest models using
        # reduced feature sets.

        model = RandomForestClassifier(
            **rf_params,
            verbose=1
        )

        start = time.perf_counter()

        model.fit(
            X_train,
            train_labels
        )

        training_seconds = (
            time.perf_counter() - start
        )

        print(
            f"\nTraining completed in "
            f"{training_seconds:.2f} seconds."
        )

    # Generate validation risk scores.

    start = time.perf_counter()

    positive_index = list(
        model.classes_
    ).index(1)

    scores = model.predict_proba(
        X_validation
    )[:, positive_index]

    inference_seconds = (
        time.perf_counter() - start
    )

    # Select thresholds only from validation data.
    # Experiment A retains its original threshold.

    if experiment != "A_full":

        threshold = select_threshold(
            validation_labels,
            scores
        )

    metrics = calculate_metrics(
        validation_labels,
        scores,
        threshold
    )

    metrics["experiment"] = experiment
    metrics["component"] = component
    metrics["feature_count"] = len(features)

    metrics["training_seconds"] = (
        training_seconds
    )

    metrics["inference_seconds"] = float(
        inference_seconds
    )

    print("\nValidation results:")

    for name in [
        "threshold",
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

    # Save reduced-feature models separately.
    # Do not overwrite the original full models.

    if experiment != "A_full":

        model_bundle = {
            "model": model,
            "experiment": experiment,
            "component": component,
            "feature_columns": features,
            "threshold": threshold,
            "prediction_horizon_hours": 24,
            "score_type": (
                "uncalibrated_random_forest_score"
            )
        }

        output_path = (
            ABLATION_MODEL_DIR
            / f"{experiment}_{component}.joblib"
        )

        joblib.dump(
            model_bundle,
            output_path,
            compress=3
        )

        print(
            f"Saved model: {output_path.name}"
        )

    save_feature_importance(
        experiment,
        component,
        model,
        features
    )

    with open(
        RESULT_DIR
        / f"{experiment}_{component}_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    return metrics


# ============================================================
# 7. GENERATE COMPARISON PLOTS
# ============================================================

def create_comparison_plots(results):

    experiment_order = [
        "A_full",
        "B_no_errors",
        "C_sensors_only"
    ]

    for metric, title in [
        ("f1", "F1-Score"),
        ("average_precision", "Average Precision"),
        ("recall", "Recall"),
        ("precision", "Precision")
    ]:

        comparison = results.pivot(
            index="component",
            columns="experiment",
            values=metric
        ).reindex(
            index=COMPONENTS,
            columns=experiment_order
        )

        ax = comparison.plot(
            kind="bar",
            figsize=(11, 6),
            width=0.75
        )

        ax.set_title(
            f"Ablation Study - {title}",
            fontweight="bold"
        )

        ax.set_xlabel("Component")
        ax.set_ylabel(title)
        ax.set_ylim(0, 1.12)

        ax.tick_params(
            axis="x",
            rotation=0
        )

        ax.legend(
            title="Experiment",
            loc="lower right"
        )

        for container in ax.containers:

            ax.bar_label(
                container,
                fmt="%.3f",
                fontsize=8,
                padding=3
            )

        plt.tight_layout()

        output_path = (
            RESULT_DIR
            / f"ablation_{metric}_comparison.png"
        )

        plt.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {output_path.name}")


# ============================================================
# 8. ANALYZE PERFORMANCE CHANGES
# ============================================================

def analyze_performance_changes(results):

    print("\n" + "=" * 70)
    print("PERFORMANCE CHANGE ANALYSIS")
    print("=" * 70)

    pivot = results.pivot(
        index="component",
        columns="experiment",
        values="f1"
    )

    comparison = pd.DataFrame({
        "component": pivot.index,

        "full_model_f1":
            pivot["A_full"].values,

        "without_errors_f1":
            pivot["B_no_errors"].values,

        "sensors_only_f1":
            pivot["C_sensors_only"].values
    })

    # Differences are expressed in percentage points.

    comparison["drop_without_errors_pp"] = (
        comparison["full_model_f1"]
        - comparison["without_errors_f1"]
    ) * 100

    comparison["drop_sensors_only_pp"] = (
        comparison["full_model_f1"]
        - comparison["sensors_only_f1"]
    ) * 100

    print(
        comparison.round(4)
        .to_string(index=False)
    )

    comparison.to_csv(
        RESULT_DIR
        / "performance_change_summary.csv",
        index=False
    )

    return comparison


# ============================================================
# 9. SAVE FINAL RESULTS
# ============================================================

def save_final_results(results):

    results = pd.DataFrame(results)

    results.to_csv(
        RESULT_DIR / "ablation_results.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("FINAL ABLATION STUDY RESULTS")
    print("=" * 70)

    display_columns = [
        "experiment",
        "component",
        "feature_count",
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

    summary = (
        results.groupby("experiment")
        .agg(
            feature_count=("feature_count", "first"),
            macro_precision=("precision", "mean"),
            macro_recall=("recall", "mean"),
            macro_f1=("f1", "mean"),
            macro_average_precision=(
                "average_precision",
                "mean"
            ),
            total_false_positives=(
                "false_positives",
                "sum"
            ),
            total_false_negatives=(
                "false_negatives",
                "sum"
            )
        )
        .reset_index()
    )

    print("\nEXPERIMENT-LEVEL SUMMARY:")

    print(
        summary.round(4)
        .to_string(index=False)
    )

    summary.to_csv(
        RESULT_DIR
        / "ablation_experiment_summary.csv",
        index=False
    )

    create_comparison_plots(results)

    analyze_performance_changes(results)

    report = {
        "status": "COMPLETED",
        "experiments": 3,
        "components": COMPONENTS,
        "models_evaluated": len(results),
        "new_models_trained": 8,
        "evaluation_dataset": "validation",
        "prediction_horizon_hours": 24,
        "test_dataset_evaluated": False,
        "threshold_selection": "Maximum validation F1",
        "score_calibration": False,
        "random_seed": RANDOM_SEED
    }

    with open(
        RESULT_DIR / "ablation_report.json",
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
    print("MaintAI - Feature Ablation Study")
    print("=" * 70)

    start = time.perf_counter()

    (
        train,
        validation,
        feature_columns,
        rf_params
    ) = load_data()

    experiments = create_feature_groups(
        feature_columns
    )

    results = []

    for experiment, features in experiments.items():

        X_train = train[features].astype(
            np.float32
        )

        X_validation = validation[
            features
        ].astype(np.float32)

        for component in COMPONENTS:

            target = f"target_{component}"

            metrics = run_experiment(
                experiment,
                component,
                features,
                X_train,
                X_validation,
                train[target].to_numpy(),
                validation[target].to_numpy(),
                rf_params
            )

            results.append(metrics)

        del X_train
        del X_validation

    save_final_results(results)

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 70)
    print("ABLATION STUDY COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(
        f"Total experiment time: "
        f"{elapsed:.2f} seconds"
    )

    print(
        f"Ablation models saved in: "
        f"{ABLATION_MODEL_DIR}"
    )

    print(
        f"Results saved in: {RESULT_DIR}"
    )

    print(
        "\nOriginal trained models remain unchanged."
    )

    print(
        "Test dataset remains reserved "
        "for final evaluation."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
