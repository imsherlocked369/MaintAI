
from pathlib import Path
import json
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
    precision_recall_curve,
    ConfusionMatrixDisplay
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

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "trained"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "model_training"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

COMPONENTS = [
    "comp1",
    "comp2",
    "comp3",
    "comp4"
]

RANDOM_SEED = 42

RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 12,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
    "class_weight": "balanced_subsample",
    "n_jobs": 4,
    "random_state": RANDOM_SEED
}


# ============================================================
# 1. LOAD TRAINING AND VALIDATION DATA
# ============================================================

def load_datasets():

    print("\nLoading model schema...", flush=True)

    with open(
        DATA_DIR / "model_schema.json",
        "r"
    ) as file:

        schema = json.load(file)

    feature_columns = schema["input_features"]
    target_columns = schema["target_columns"]

    if len(feature_columns) != 97:
        raise ValueError(
            "Expected 97 input features."
        )

    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError(
            "Duplicate input feature names."
        )

    forbidden = set(
        target_columns
        + ["datetime", "machineID"]
    )

    if forbidden.intersection(feature_columns):
        raise ValueError(
            "Target or identification column "
            "included in model inputs."
        )

    if schema["prediction_horizon_hours"] != 24:
        raise ValueError(
            "Unexpected prediction horizon."
        )

    print("Loading training data...", flush=True)

    train = pd.read_parquet(
        DATA_DIR / "train.parquet",
        columns=feature_columns + target_columns
    )

    print("Loading validation data...", flush=True)

    validation = pd.read_parquet(
        DATA_DIR / "validation.parquet",
        columns=feature_columns + target_columns
    )

    X_train = train[feature_columns].astype(
        np.float32
    )

    X_validation = validation[
        feature_columns
    ].astype(np.float32)

    y_train = train[target_columns].copy()

    y_validation = validation[
        target_columns
    ].copy()

    del train
    del validation

    print(f"Training shape: {X_train.shape}")
    print(f"Validation shape: {X_validation.shape}")

    print(
        "Test dataset intentionally not loaded."
    )

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
        feature_columns,
        schema
    )


# ============================================================
# 2. SELECT THRESHOLD USING VALIDATION DATA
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

    # The final precision and recall values
    # do not have a corresponding threshold.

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

    best_threshold = float(
        thresholds[best_index]
    )

    return best_threshold


# ============================================================
# 3. CALCULATE MODEL METRICS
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
                y_true, predictions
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
                y_true, scores
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true, scores
            )
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),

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
# 4. SAVE CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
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
        ax=ax,
        colorbar=False
    )

    ax.set_title(
        f"{component} - Validation Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        RESULT_DIR
        / f"{component}_confusion_matrix.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 5. SAVE PRECISION-RECALL CURVE
# ============================================================

def save_precision_recall_curve(
    component,
    y_true,
    scores,
    metrics
):

    precision, recall, _ = (
        precision_recall_curve(
            y_true, scores
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ap = metrics["average_precision"]

    ax.plot(
        recall,
        precision,
        linewidth=2,
        label=f"Random Forest (AP = {ap:.4f})"
    )

    ax.axhline(
        np.mean(y_true),
        linestyle="--",
        color="gray",
        label="Random ranking baseline"
    )

    ax.scatter(
        metrics["recall"],
        metrics["precision"],
        color="red",
        s=65,
        label="Selected threshold",
        zorder=5
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title(
        f"{component} - Precision-Recall Curve"
    )

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        RESULT_DIR
        / f"{component}_precision_recall.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 6. SAVE FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    component,
    model,
    feature_columns
):

    importance = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    ).reset_index(drop=True)

    importance.to_csv(
        RESULT_DIR
        / f"{component}_feature_importance.csv",
        index=False
    )

    top_features = (
        importance
        .head(15)
        .sort_values("importance")
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.barh(
        top_features["feature"],
        top_features["importance"],
        color="steelblue"
    )

    ax.set_xlabel(
        "Impurity-based feature importance"
    )

    ax.set_title(
        f"{component} - Top 15 Features"
    )

    fig.tight_layout()

    fig.savefig(
        RESULT_DIR
        / f"{component}_feature_importance.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nTop five important features:")

    print(
        importance.head(5)
        .round(5)
        .to_string(index=False)
    )


# ============================================================
# 7. TRAIN ONE COMPONENT MODEL
# ============================================================

def train_component(
    component,
    X_train,
    X_validation,
    y_train,
    y_validation,
    feature_columns
):

    print("\n" + "=" * 70)
    print(
        f"TRAINING MODEL: {component}",
        flush=True
    )
    print("=" * 70)

    target = f"target_{component}"

    train_labels = y_train[target].to_numpy()

    validation_labels = (
        y_validation[target].to_numpy()
    )

    if set(np.unique(train_labels)) != {0, 1}:
        raise ValueError(
            f"{component}: Invalid training classes."
        )

    if set(np.unique(validation_labels)) != {0, 1}:
        raise ValueError(
            f"{component}: Invalid validation classes."
        )

    print(
        f"Positive training observations: "
        f"{train_labels.sum():,}"
    )

    print(
        f"Negative training observations: "
        f"{len(train_labels) - train_labels.sum():,}"
    )

    model = RandomForestClassifier(
        **RF_PARAMS,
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

    # --------------------------------------------------------
    # Validation risk scores
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Evaluate default and selected thresholds
    # --------------------------------------------------------

    default_metrics, _ = calculate_metrics(
        validation_labels,
        scores,
        threshold=0.5
    )

    threshold = select_threshold(
        validation_labels,
        scores
    )

    metrics, predictions = calculate_metrics(
        validation_labels,
        scores,
        threshold
    )

    metrics["component"] = component

    metrics["training_seconds"] = float(
        training_seconds
    )

    metrics["validation_inference_seconds"] = float(
        inference_seconds
    )

    metrics["default_threshold_f1"] = (
        default_metrics["f1"]
    )

    print("\nValidation results:")

    for name in [
        "threshold",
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
        f"True positives: "
        f"{metrics['true_positives']:,}"
    )

    print(
        f"False positives: "
        f"{metrics['false_positives']:,}"
    )

    print(
        f"False negatives: "
        f"{metrics['false_negatives']:,}"
    )

    # --------------------------------------------------------
    # Save model and inference configuration
    # --------------------------------------------------------

    model_bundle = {
        "model": model,
        "component": component,
        "feature_columns": feature_columns,
        "threshold": threshold,
        "prediction_horizon_hours": 24,
        "score_type": (
            "uncalibrated_random_forest_score"
        )
    }

    output_path = (
        MODEL_DIR
        / f"random_forest_{component}.joblib"
    )

    joblib.dump(
        model_bundle,
        output_path,
        compress=3
    )

    print(
        f"\nSaved model: {output_path.name}"
    )

    # --------------------------------------------------------
    # Save visualizations
    # --------------------------------------------------------

    save_confusion_matrix(
        component,
        validation_labels,
        predictions
    )

    save_precision_recall_curve(
        component,
        validation_labels,
        scores,
        metrics
    )

    save_feature_importance(
        component,
        model,
        feature_columns
    )

    with open(
        RESULT_DIR
        / f"{component}_validation_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    return metrics


# ============================================================
# 8. SAVE MODEL COMPARISON
# ============================================================

def save_model_summary(results, schema):

    summary = pd.DataFrame(results)

    summary.to_csv(
        RESULT_DIR
        / "validation_model_comparison.csv",
        index=False
    )

    display_columns = [
        "component",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "roc_auc",
        "false_positives",
        "false_negatives"
    ]

    print("\n" + "=" * 70)
    print("FINAL VALIDATION MODEL COMPARISON")
    print("=" * 70)

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    comparison = summary.set_index(
        "component"
    )[
        [
            "precision",
            "recall",
            "f1",
            "average_precision"
        ]
    ]

    ax = comparison.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.75
    )

    ax.set_title(
        "Component Failure Prediction - Validation"
    )

    ax.set_ylabel("Score")
    ax.set_xlabel("Component")
    ax.set_ylim(0, 1.05)

    ax.tick_params(
        axis="x",
        rotation=0
    )

    ax.legend(loc="lower right")

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR
        / "validation_model_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    registry = {
        "algorithm": "RandomForestClassifier",

        "hyperparameters": RF_PARAMS,

        "prediction_horizon_hours": 24,

        "feature_columns": (
            schema["input_features"]
        ),

        "threshold_selection": (
            "Maximum validation F1 score"
        ),

        "test_dataset_evaluated": False,

        "score_calibration": False,

        "models": {
            row["component"]: {
                "file": (
                    f"random_forest_"
                    f"{row['component']}.joblib"
                ),
                "threshold": row["threshold"]
            }
            for row in results
        }
    }

    with open(
        MODEL_DIR / "model_registry.json",
        "w"
    ) as file:

        json.dump(
            registry,
            file,
            indent=4
        )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("MaintAI - Random Forest Model Training")
    print("=" * 70)

    start = time.perf_counter()

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        feature_columns,
        schema
    ) = load_datasets()

    results = []

    for component in COMPONENTS:

        metrics = train_component(
            component,
            X_train,
            X_validation,
            y_train,
            y_validation,
            feature_columns
        )

        results.append(metrics)

    save_model_summary(
        results,
        schema
    )

    elapsed = time.perf_counter() - start

    print("\n" + "=" * 70)
    print("ALL FOUR MODELS TRAINED SUCCESSFULLY")
    print("=" * 70)

    print(
        f"Total training pipeline time: "
        f"{elapsed:.2f} seconds"
    )

    print(f"Models saved in: {MODEL_DIR}")
    print(f"Results saved in: {RESULT_DIR}")

    print(
        "\nThe test dataset remains reserved "
        "for final evaluation."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()
