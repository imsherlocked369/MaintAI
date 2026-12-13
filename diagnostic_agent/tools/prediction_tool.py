
from pathlib import Path
from functools import lru_cache
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "features"
    / "machine_features.parquet"
)

TRAINED_DIR = (
    PROJECT_ROOT / "models" / "trained"
)

ABLATION_DIR = (
    PROJECT_ROOT / "models" / "ablation"
)

SCHEMA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "training"
    / "model_schema.json"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "diagnostic_tools"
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

PREDICTION_HORIZON = 24

CONFIGURATIONS = {
    "A_full": {
        "feature_count": 97,
        "description": (
            "Sensors, errors, maintenance "
            "history and machine metadata"
        )
    },

    "B_no_errors": {
        "feature_count": 77,
        "description": (
            "Sensors, maintenance history "
            "and machine metadata"
        )
    },

    "C_sensors_only": {
        "feature_count": 64,
        "description": (
            "Current and historical sensor data"
        )
    }
}


# ============================================================
# 1. LOAD FEATURE SCHEMA
# ============================================================

@lru_cache(maxsize=1)
def load_feature_schema():

    if not SCHEMA_PATH.exists():

        raise FileNotFoundError(
            f"Missing model schema: {SCHEMA_PATH}"
        )

    with open(
        SCHEMA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        schema = json.load(file)

    if schema["prediction_horizon_hours"] != 24:

        raise ValueError(
            "Unexpected prediction horizon."
        )

    features = schema["input_features"]

    if len(features) != 97:

        raise ValueError(
            "Unexpected number of input features."
        )

    if len(set(features)) != len(features):

        raise ValueError(
            "Duplicate feature names."
        )

    return schema


# ============================================================
# 2. GET FEATURES FOR EACH CONFIGURATION
# ============================================================

def get_configuration_features(configuration):

    schema = load_feature_schema()

    features = schema["input_features"]

    if configuration == "A_full":

        selected = features.copy()

    elif configuration == "B_no_errors":

        selected = [
            feature
            for feature in features
            if not feature.startswith("error")
        ]

    elif configuration == "C_sensors_only":

        selected = [
            feature
            for feature in features
            if any(
                feature == sensor
                or feature.startswith(sensor + "_")
                for sensor in SENSORS
            )
        ]

    else:

        raise ValueError(
            f"Unknown configuration: {configuration}"
        )

    expected_count = CONFIGURATIONS[
        configuration
    ]["feature_count"]

    if len(selected) != expected_count:

        raise ValueError(
            "Configuration feature count mismatch."
        )

    return selected


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

@lru_cache(maxsize=12)
def load_model(configuration, component):

    if configuration not in CONFIGURATIONS:

        raise ValueError(
            f"Unknown configuration: {configuration}"
        )

    if component not in COMPONENTS:

        raise ValueError(
            f"Unknown component: {component}"
        )

    if configuration == "A_full":

        model_path = (
            TRAINED_DIR
            / f"random_forest_{component}.joblib"
        )

    else:

        model_path = (
            ABLATION_DIR
            / f"{configuration}_{component}.joblib"
        )

    if not model_path.exists():

        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    # Load only trusted, locally trained model files.

    bundle = joblib.load(model_path)

    if bundle["component"] != component:

        raise ValueError(
            "Model component mismatch."
        )

    if bundle["prediction_horizon_hours"] != 24:

        raise ValueError(
            "Model horizon mismatch."
        )

    expected_features = (
        get_configuration_features(configuration)
    )

    if bundle["feature_columns"] != expected_features:

        raise ValueError(
            "Saved model feature schema mismatch."
        )

    threshold = float(bundle["threshold"])

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Invalid classification threshold."
        )

    model = bundle["model"]

    if set(model.classes_) != {0, 1}:

        raise ValueError(
            "Invalid model classification classes."
        )

    # Single-row predictions do not require
    # multiple parallel CPU workers.

    model.set_params(
        verbose=0,
        n_jobs=1
    )

    return bundle


# ============================================================
# 4. RETRIEVE FEATURES AT EXACT TIMESTAMP
# ============================================================

def get_machine_features(
    machine_id,
    timestamp,
    configuration
):

    if not FEATURE_PATH.exists():

        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURE_PATH}"
        )

    feature_columns = (
        get_configuration_features(configuration)
    )

    # Read only the requested machine and timestamp.
    # Do not read target labels or future failure records.

    row = pd.read_parquet(
        FEATURE_PATH,

        columns=[
            "machineID",
            "datetime"
        ] + feature_columns,

        filters=[
            ("machineID", "==", machine_id),
            (
                "datetime",
                "==",
                timestamp.to_pydatetime()
            )
        ],

        engine="pyarrow"
    )

    if row.empty:

        raise ValueError(
            "No feature record found for "
            f"machine {machine_id} at {timestamp}. "
            "The timestamp may be outside the "
            "dataset or feature warm-up period."
        )

    if len(row) != 1:

        raise ValueError(
            "Duplicate machine-time feature records."
        )

    actual_timestamp = pd.Timestamp(
        row["datetime"].iloc[0]
    )

    if actual_timestamp != timestamp:

        raise ValueError(
            "Retrieved timestamp does not match request."
        )

    if int(row["machineID"].iloc[0]) != machine_id:

        raise ValueError(
            "Retrieved machine does not match request."
        )

    X = row[feature_columns].astype(np.float32)

    if not np.isfinite(X.to_numpy()).all():

        raise ValueError(
            "Missing or non-finite model input features."
        )

    return X


# ============================================================
# 5. PREDICT ONE COMPONENT
# ============================================================

def predict_component(
    component,
    configuration,
    X
):

    bundle = load_model(
        configuration,
        component
    )

    model = bundle["model"]

    features = bundle["feature_columns"]

    threshold = float(
        bundle["threshold"]
    )

    X_component = X[features]

    positive_index = list(
        model.classes_
    ).index(1)

    score = float(
        model.predict_proba(
            X_component
        )[0, positive_index]
    )

    flagged = bool(
        score >= threshold
    )

    return {
        "component": component,

        "risk_score": round(score, 8),

        "decision_threshold": round(
            threshold, 8
        ),

        "threshold_exceeded": flagged,

        "decision": (
            "investigation_recommended"
            if flagged
            else "below_threshold"
        )
    }


# ============================================================
# 6. MAIN CALLABLE PREDICTION TOOL
# ============================================================

def predict_failure(
    machine_id: int,
    timestamp: str,
    configuration: str = "A_full",
    *,
    as_of: str
) -> dict:

    """
    Predict whether machine components may fail
    during the next 24 hours.

    Parameters
    ----------
    machine_id:
        Industrial machine identifier.

    timestamp:
        Hour at which the prediction is requested.

    configuration:
        A_full, B_no_errors or C_sensors_only.

    as_of:
        Current simulation clock.
        Predictions cannot use timestamps after it.

    Returns
    -------
    dict:
        Component risk scores, thresholds,
        flagged components and limitations.
    """

    start = time.perf_counter()

    try:

        if (
            isinstance(machine_id, bool)
            or not isinstance(machine_id, int)
            or machine_id <= 0
        ):

            raise ValueError(
                "machine_id must be a positive integer."
            )

        if configuration not in CONFIGURATIONS:

            raise ValueError(
                "Configuration must be A_full, "
                "B_no_errors or C_sensors_only."
            )

        prediction_time = pd.Timestamp(timestamp)

        simulation_time = pd.Timestamp(as_of)

        if (
            pd.isna(prediction_time)
            or pd.isna(simulation_time)
        ):

            raise ValueError(
                "Invalid prediction or simulation timestamp."
            )

        if (
            prediction_time.tzinfo is not None
            or simulation_time.tzinfo is not None
        ):

            raise ValueError(
                "Use timezone-naive dataset timestamps."
            )

        if prediction_time != prediction_time.floor("h"):

            raise ValueError(
                "Prediction timestamp must be an exact hour."
            )

        # Prevent requests beyond the simulation clock.

        if prediction_time > simulation_time:

            raise ValueError(
                "Future prediction requests are not allowed."
            )

        # Retrieve historical features for the
        # requested information configuration.

        X = get_machine_features(
            machine_id,
            prediction_time,
            configuration
        )

        component_results = []

        for component in COMPONENTS:

            result = predict_component(
                component,
                configuration,
                X
            )

            component_results.append(result)

        flagged_components = [
            result["component"]
            for result in component_results
            if result["threshold_exceeded"]
        ]

        risk_scores = {
            result["component"]:
            result["risk_score"]

            for result in component_results
        }

        limitations = [
            "Risk scores are not calibrated probabilities.",

            "Models were trained on a synthetic dataset.",

            "Predictions are not confirmed physical diagnoses.",

            "A prediction below threshold does not guarantee "
            "that the machine is healthy."
        ]

        if configuration == "B_no_errors":

            limitations.append(
                "Historical error features are excluded. "
                "Additional investigation is recommended."
            )

        if configuration == "C_sensors_only":

            limitations.append(
                "Sensor-only screening has low precision. "
                "Do not use it as the sole basis "
                "for maintenance authorization."
            )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        response = {
            "status": "success",

            "tool": "predict_failure",

            "machine_id": machine_id,

            "prediction_timestamp": str(
                prediction_time
            ),

            "simulation_time": str(
                simulation_time
            ),

            "prediction_horizon_hours": (
                PREDICTION_HORIZON
            ),

            "configuration": configuration,

            "configuration_description":
                CONFIGURATIONS[
                    configuration
                ]["description"],

            "input_feature_count": int(
                X.shape[1]
            ),

            "component_risk_scores": risk_scores,

            "component_results": component_results,

            "flagged_components": flagged_components,

            "investigation_recommended": bool(
                flagged_components
            ),

            "screening_only": (
                configuration == "C_sensors_only"
            ),

            "score_type": (
                "uncalibrated_random_forest_score"
            ),

            "limitations": limitations,

            "execution_time_ms": round(
                elapsed_ms, 2
            )
        }

        return response

    except Exception as error:

        # Return structured errors that an agent
        # can interpret instead of inventing predictions.

        return {
            "status": "error",

            "tool": "predict_failure",

            "machine_id": machine_id,

            "timestamp": str(timestamp),

            "configuration": configuration,

            "error_type": type(error).__name__,

            "message": str(error)
        }


# ============================================================
# 7. TEST THE PREDICTION TOOL
# ============================================================

def run_demo(
    machine_id=25,
    timestamp="2015-11-15 10:00:00"
):

    print("=" * 70)
    print("MaintAI - Failure Prediction Tool")
    print("=" * 70)

    results = []

    for configuration in CONFIGURATIONS:

        print("\n" + "=" * 70)

        print(
            f"TESTING CONFIGURATION: {configuration}"
        )

        print("=" * 70)

        result = predict_failure(
            machine_id=machine_id,
            timestamp=timestamp,
            configuration=configuration,
            as_of=timestamp
        )

        print(
            json.dumps(
                result,
                indent=4,
                allow_nan=False
            )
        )

        results.append(result)

    # Check that a future timestamp is rejected.

    future_timestamp = str(
        pd.Timestamp(timestamp)
        + pd.Timedelta(hours=1)
    )

    future_test = predict_failure(
        machine_id=machine_id,
        timestamp=future_timestamp,
        configuration="A_full",
        as_of=timestamp
    )

    future_guard_passed = (
        future_test["status"] == "error"
        and "Future prediction" in future_test["message"]
    )

    all_passed = (
        all(
            result["status"] == "success"
            for result in results
        )
        and future_guard_passed
    )

    print("\n" + "=" * 70)
    print("PREDICTION TOOL TEST SUMMARY")
    print("=" * 70)

    for result in results:

        configuration = result["configuration"]

        status = result["status"]

        print(
            f"{configuration}: {status.upper()}"
        )

    print(
        "Future timestamp guard:",
        "PASSED" if future_guard_passed else "FAILED"
    )

    report = {
        "status": (
            "PASSED" if all_passed else "FAILED"
        ),

        "machine_id": machine_id,

        "timestamp": timestamp,

        "configuration_results": results,

        "future_timestamp_guard": future_test,

        "future_guard_passed": future_guard_passed
    }

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        RESULT_DIR
        / "prediction_tool_test.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print(f"\nReport saved: {output_path}")

    if all_passed:

        print(
            "\nPREDICTION TOOL TEST "
            "COMPLETED SUCCESSFULLY"
        )

    else:

        print("\nPREDICTION TOOL TEST FAILED")

        raise SystemExit(1)


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MaintAI prediction tool test"
    )

    parser.add_argument(
        "--machine",
        type=int,
        default=25
    )

    parser.add_argument(
        "--timestamp",
        default="2015-11-15 10:00:00"
    )

    args = parser.parse_args()

    run_demo(
        machine_id=args.machine,
        timestamp=args.timestamp
    )
