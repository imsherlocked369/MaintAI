
from pathlib import Path
from copy import deepcopy
import argparse
import json
import time

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "diagnostic_tools"
)

TRAINING_ANALYSIS_DIR = (
    PROJECT_ROOT
    / "results"
    / "failure_analysis"
)

TEMPORAL_SPLIT_PATH = (
    TRAINING_ANALYSIS_DIR
    / "temporal_split.json"
)

COMPONENTS = [
    "comp1",
    "comp2",
    "comp3",
    "comp4"
]

EXPECTED_TRAINING_END = pd.Timestamp(
    "2015-08-08 06:00:00"
)


# ============================================================
# 1. TRAINING-PERIOD KNOWLEDGE SNAPSHOT
# ============================================================

# Values are transcribed from the earlier
# matched failure-control analysis.
#
# These findings describe statistical associations.
# They are not verified physical fault definitions.

COMPONENT_KNOWLEDGE = {

    "comp1": {

        "associated_sensor": "volt",

        "sensor_name": "Voltage",

        "mean_relationship":
            "higher_mean_in_pre_failure_windows",

        "matched_failure_control_pairs": 119,

        "pre_failure_sensor_mean": 190.636,

        "control_sensor_mean": 171.055,

        "relative_mean_difference_percent":
            11.447,

        "standardized_mean_difference":
            4.952,

        "associated_errors": [

            {
                "error_id": "error1",

                "failure_windows_with_error": 119,

                "control_windows_with_error": 0
            }
        ]
    },

    "comp2": {

        "associated_sensor": "rotate",

        "sensor_name": "Rotation",

        "mean_relationship":
            "lower_mean_in_pre_failure_windows",

        "matched_failure_control_pairs": 150,

        "pre_failure_sensor_mean": 368.727,

        "control_sensor_mean": 447.709,

        "relative_mean_difference_percent":
            -17.641,

        "standardized_mean_difference":
            -5.626,

        "associated_errors": [

            {
                "error_id": "error2",

                "failure_windows_with_error": 150,

                "control_windows_with_error": 1
            },

            {
                "error_id": "error3",

                "failure_windows_with_error": 150,

                "control_windows_with_error": 4
            }
        ]
    },

    "comp3": {

        "associated_sensor": "pressure",

        "sensor_name": "Pressure",

        "mean_relationship":
            "higher_mean_in_pre_failure_windows",

        "matched_failure_control_pairs": 77,

        "pre_failure_sensor_mean": 126.069,

        "control_sensor_mean": 100.533,

        "relative_mean_difference_percent":
            25.400,

        "standardized_mean_difference":
            7.330,

        "associated_errors": [

            {
                "error_id": "error4",

                "failure_windows_with_error": 77,

                "control_windows_with_error": 1
            }
        ]
    },

    "comp4": {

        "associated_sensor": "vibration",

        "sensor_name": "Vibration",

        "mean_relationship":
            "higher_mean_in_pre_failure_windows",

        "matched_failure_control_pairs": 107,

        "pre_failure_sensor_mean": 50.411,

        "control_sensor_mean": 40.120,

        "relative_mean_difference_percent":
            25.649,

        "standardized_mean_difference":
            6.991,

        "associated_errors": [

            {
                "error_id": "error5",

                "failure_windows_with_error": 107,

                "control_windows_with_error": 0
            }
        ]
    }
}


# ============================================================
# 2. VALIDATE KNOWLEDGE PROVENANCE
# ============================================================

def validate_knowledge_source():

    if not TEMPORAL_SPLIT_PATH.exists():

        raise FileNotFoundError(
            "Training-period split configuration "
            "is unavailable."
        )

    with open(
        TEMPORAL_SPLIT_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        split = json.load(file)

    training_end = pd.Timestamp(
        split["training_end_exclusive"]
    )

    if training_end != EXPECTED_TRAINING_END:

        raise ValueError(
            "Training split has changed. "
            "The knowledge snapshot must be "
            "regenerated from the training data."
        )

    return training_end


# ============================================================
# 3. PREPARE COMPONENT SIGNATURE
# ============================================================

def prepare_signature(component):

    signature = deepcopy(
        COMPONENT_KNOWLEDGE[component]
    )

    signature["temporal_trend_established"] = False

    pair_count = signature[
        "matched_failure_control_pairs"
    ]

    error_ids = []

    for error in signature["associated_errors"]:

        failure_count = error[
            "failure_windows_with_error"
        ]

        control_count = error[
            "control_windows_with_error"
        ]

        error[
            "failure_window_frequency_percent"
        ] = round(
            failure_count / pair_count * 100,
            2
        )

        error[
            "control_window_frequency_percent"
        ] = round(
            control_count / pair_count * 100,
            2
        )

        error_ids.append(
            error["error_id"]
        )

    signature["associated_error_ids"] = (
        error_ids
    )

    signature["suggested_investigation"] = {

        "sensor_to_investigate":
            signature["associated_sensor"],

        "sensor_lookback_hours": 48,

        "error_types_to_investigate":
            error_ids,

        "error_lookback_hours": 24,

        "check_maintenance_history": True,

        "compare_historical_baseline": True
    }

    return signature


# ============================================================
# 4. COMPONENT KNOWLEDGE TOOL
# ============================================================

def get_component_signature(
    component: str = "all",
    *,
    as_of: str
) -> dict:

    """
    Retrieve training-period statistical
    associations for machine component failures.

    Parameters
    ----------
    component:
        all, comp1, comp2, comp3 or comp4.

    as_of:
        Trusted simulation timestamp.

    Returns
    -------
    dict:
        Component signatures, associated sensors,
        historical error frequencies and limitations.
    """

    start = time.perf_counter()

    try:

        if component not in (
            ["all"] + COMPONENTS
        ):

            raise ValueError(
                "component must be all or "
                "comp1 through comp4."
            )

        simulation_time = pd.Timestamp(as_of)

        if pd.isna(simulation_time):

            raise ValueError(
                "Invalid simulation timestamp."
            )

        if simulation_time.tzinfo is not None:

            raise ValueError(
                "Use timezone-naive dataset timestamps."
            )

        training_end = (
            validate_knowledge_source()
        )

        # The knowledge snapshot cannot be used
        # before the training period has completed.

        if simulation_time < training_end:

            raise ValueError(
                "Training-period knowledge is not "
                "available at this simulation time."
            )

        if component == "all":

            selected_components = COMPONENTS

        else:

            selected_components = [component]

        signatures = {}

        for selected in selected_components:

            signatures[selected] = (
                prepare_signature(selected)
            )

        return {

            "status": "success",

            "tool": "get_component_signature",

            "component_filter": component,

            "simulation_time": str(
                simulation_time
            ),

            "knowledge_source": {

                "dataset": (
                    "Microsoft Azure "
                    "Predictive Maintenance"
                ),

                "analysis": (
                    "Matched failure-control analysis"
                ),

                "knowledge_representation": (
                    "Fixed training-period "
                    "statistical snapshot"
                ),

                "training_end_exclusive":
                    str(training_end),

                "sensor_analysis_window_hours":
                    48,

                "error_analysis_window_hours":
                    24,

                "total_matched_pairs":
                    453,

                "validation_data_used": False,

                "test_data_used": False,

                "source_reports": [

                    "sensor_failure_associations.csv",

                    "error_failure_associations.csv",

                    "component_pattern_summary.csv"
                ]
            },

            "component_signatures": signatures,

            "limitations": [

                "Historical associations do not "
                "establish physical causation.",

                "Error identifiers have no "
                "verified physical descriptions.",

                "Sensor means are descriptive "
                "statistics, not safety thresholds.",

                "Mean differences compare pre-failure and control windows; "
                "they do not establish temporal trends.",

                "Matched control windows may "
                "overlap or be reused.",

                "The dataset is synthetic and "
                "may contain strong artificial patterns.",

                "Historical error frequencies "
                "are not individual failure probabilities.",

                "A suggested investigation is "
                "not a confirmed diagnosis.",

                "The knowledge snapshot must "
                "be updated if the training "
                "dataset or analysis changes."
            ],

            "execution_time_ms": round(
                (
                    time.perf_counter() - start
                ) * 1000,
                2
            )
        }

    except Exception as error:

        return {

            "status": "error",

            "tool": "get_component_signature",

            "component_filter": component,

            "error_type": type(error).__name__,

            "message": str(error)
        }


# ============================================================
# 5. TEST THE KNOWLEDGE TOOL
# ============================================================

def run_demo(
    timestamp="2015-11-15 10:00:00"
):

    print("=" * 70)

    print(
        "MaintAI - Diagnostic Knowledge Tool"
    )

    print("=" * 70)

    print("\nTEST 1: ALL COMPONENT SIGNATURES")

    all_signatures = get_component_signature(
        component="all",
        as_of=timestamp
    )

    print(
        json.dumps(
            all_signatures,
            indent=4,
            allow_nan=False
        )
    )

    individual_results = {}

    for component in COMPONENTS:

        print("\n" + "=" * 70)

        print(
            f"TESTING COMPONENT: {component}"
        )

        print("=" * 70)

        result = get_component_signature(
            component=component,
            as_of=timestamp
        )

        individual_results[component] = result

        print(
            json.dumps(
                result,
                indent=4,
                allow_nan=False
            )
        )

    # Test unsupported components.

    invalid_component = (
        get_component_signature(
            component="comp99",
            as_of=timestamp
        )
    )

    # Prevent use of knowledge before
    # the training period is complete.

    early_timestamp = (
        get_component_signature(
            component="comp1",
            as_of="2015-01-15 10:00:00"
        )
    )

    invalid_timestamp = (
        get_component_signature(
            component="comp1",
            as_of="not-a-timestamp"
        )
    )

    # Check individual and combined results.

    signatures_consistent = False

    total_pair_count_correct = False

    error_frequencies_valid = False

    if all_signatures["status"] == "success":

        signatures = all_signatures[
            "component_signatures"
        ]

        signatures_consistent = all(

            individual_results[c]["status"]
            == "success"

            and signatures[c]
            == individual_results[c][
                "component_signatures"
            ][c]

            for c in COMPONENTS
        )

        total_pair_count_correct = (

            sum(
                signature[
                    "matched_failure_control_pairs"
                ]

                for signature
                in signatures.values()
            )

            == 453
        )

        error_frequencies_valid = all(

            0 <= error[
                "failure_window_frequency_percent"
            ] <= 100

            and 0 <= error[
                "control_window_frequency_percent"
            ] <= 100

            for signature in signatures.values()

            for error in signature[
                "associated_errors"
            ]
        )

    expected_sensors = {

        "comp1": "volt",

        "comp2": "rotate",

        "comp3": "pressure",

        "comp4": "vibration"
    }

    sensor_mapping_correct = False

    if all_signatures["status"] == "success":

        sensor_mapping_correct = all(

            all_signatures[
                "component_signatures"
            ][component][
                "associated_sensor"
            ] == expected_sensor

            for component, expected_sensor

            in expected_sensors.items()
        )

    expected_relationships = {
        "comp1": "higher_mean_in_pre_failure_windows",
        "comp2": "lower_mean_in_pre_failure_windows",
        "comp3": "higher_mean_in_pre_failure_windows",
        "comp4": "higher_mean_in_pre_failure_windows"
    }

    returned = all_signatures.get("component_signatures", {})

    checks = {
        "Correct mean relationships": all(
            returned.get(c, {}).get("mean_relationship") == expected
            for c, expected in expected_relationships.items()
        ),

        "Mean relationships agree with values": (
            len(returned) == 4 and all(
                (v["pre_failure_sensor_mean"] > v["control_sensor_mean"]
                 and v["mean_relationship"] == "higher_mean_in_pre_failure_windows")
                or (v["pre_failure_sensor_mean"] < v["control_sensor_mean"]
                    and v["mean_relationship"] == "lower_mean_in_pre_failure_windows")
                for v in returned.values()
            )
        ),

        "No unsupported temporal direction": (
            len(returned) == 4 and all(
                v.get("temporal_trend_established") is False
                and "observed_pre_failure_direction" not in v
                for v in returned.values()
            )
        ),

        "All component signatures": (

            all_signatures["status"] == "success"

            and len(
                all_signatures.get(
                    "component_signatures",
                    {}
                )
            ) == 4
        ),

        "Component 1 retrieval": (

            individual_results[
                "comp1"
            ]["status"] == "success"
        ),

        "Component 2 retrieval": (

            individual_results[
                "comp2"
            ]["status"] == "success"
        ),

        "Component 3 retrieval": (

            individual_results[
                "comp3"
            ]["status"] == "success"
        ),

        "Component 4 retrieval": (

            individual_results[
                "comp4"
            ]["status"] == "success"
        ),

        "Invalid component guard": (

            invalid_component["status"]
            == "error"
        ),

        "Training knowledge timestamp guard": (

            early_timestamp["status"] == "error"

            and "not available" in
            early_timestamp["message"]
        ),

        "Invalid timestamp guard": (

            invalid_timestamp["status"]
            == "error"
        ),

        "Signature consistency":
            signatures_consistent,

        "Matched pair count consistency":
            total_pair_count_correct,

        "Error frequency validity":
            error_frequencies_valid,

        "Sensor association consistency":
            sensor_mapping_correct
    }

    print("\n" + "=" * 70)

    print("KNOWLEDGE TOOL TEST SUMMARY")

    print("=" * 70)

    for name, passed in checks.items():

        status = (
            "PASSED" if passed else "FAILED"
        )

        print(f"{name}: {status}")

    all_passed = all(checks.values())

    report = {

        "status": (
            "PASSED" if all_passed else "FAILED"
        ),

        "timestamp": timestamp,

        "total_tests": len(checks),

        "passed_tests": sum(
            bool(value)
            for value in checks.values()
        ),

        "checks": {

            name: bool(passed)

            for name, passed
            in checks.items()
        },

        "all_signatures": all_signatures,

        "individual_results":
            individual_results,

        "invalid_component_test":
            invalid_component,

        "early_timestamp_test":
            early_timestamp,

        "invalid_timestamp_test":
            invalid_timestamp
    }

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        RESULT_DIR
        / "knowledge_tools_corrected_test.json"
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

    print(
        f"Tests passed: "
        f"{report['passed_tests']}/{len(checks)}"
    )

    if all_passed:

        print(
            "\nKNOWLEDGE TOOL TEST "
            "COMPLETED SUCCESSFULLY"
        )

    else:

        print(
            "\nKNOWLEDGE TOOL TEST FAILED"
        )

        raise SystemExit(1)


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MaintAI knowledge tool test"
    )

    parser.add_argument(
        "--timestamp",
        default="2015-11-15 10:00:00"
    )

    args = parser.parse_args()

    run_demo(
        timestamp=args.timestamp
    )
