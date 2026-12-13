
from pathlib import Path
import argparse
import json
import time

import numpy as np
import pandas as pd

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __package__:
    from .sensor_tools import (
        validate_request,
        get_machine_metadata,
        read_telemetry,
        SENSORS
    )

    from .prediction_tool import (
        get_machine_features
    )

    from .history_tools import (
        get_error_history,
        get_maintenance_history
    )

else:
    from diagnostic_agent.tools.sensor_tools import (
        validate_request,
        get_machine_metadata,
        read_telemetry,
        SENSORS
    )

    from diagnostic_agent.tools.prediction_tool import (
        get_machine_features
    )

    from diagnostic_agent.tools.history_tools import (
        get_error_history,
        get_maintenance_history
    )


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "diagnostic_tools"
)

MIN_BASELINE_COVERAGE = 0.90

REQUIRED_SENSOR_HOURS = 48

MAX_BASELINE_DAYS = 90

MAX_RECENT_HOURS = 168

DATA_SOURCES = [
    "telemetry",
    "errors",
    "maintenance",
    "metadata"
]

CONFIGURATION_REQUIREMENTS = {
    "A_full": [
        "telemetry",
        "errors",
        "maintenance",
        "metadata"
    ],

    "B_no_errors": [
        "telemetry",
        "maintenance",
        "metadata"
    ],

    "C_sensors_only": [
        "telemetry"
    ]
}


# ============================================================
# 1. COMMON HELPERS
# ============================================================

def validate_integer(
    value,
    minimum,
    maximum,
    name
):

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):

        raise ValueError(
            f"{name} must be an integer "
            f"between {minimum} and {maximum}."
        )


def round_value(value):

    if value is None:

        return None

    value = float(value)

    if not np.isfinite(value):

        return None

    return round(value, 4)


def check_hourly_coverage(
    telemetry,
    start_time,
    expected_hours
):

    expected = pd.date_range(
        start=start_time,
        periods=expected_hours,
        freq="h"
    )

    actual = pd.DatetimeIndex(
        telemetry["datetime"]
    )

    missing = expected.difference(actual)

    unexpected = actual.difference(expected)

    return {
        "expected_observations": expected_hours,

        "available_observations": len(actual),

        "missing_observations": len(missing),

        "unexpected_observations": len(unexpected),

        "coverage_percentage": round(
            (
                len(expected.intersection(actual))
                / expected_hours
            ) * 100,
            2
        ),

        "complete_window": bool(
            actual.equals(expected)
        )
    }


# ============================================================
# 2. COMPARE SENSOR STATISTICS
# ============================================================

def compare_sensor_statistics(
    historical,
    recent,
    sensor
):

    historical_values = historical[
        sensor
    ].to_numpy(dtype=float)

    recent_values = recent[
        sensor
    ].to_numpy(dtype=float)

    historical_mean = float(
        np.mean(historical_values)
    )

    historical_std = float(
        np.std(
            historical_values,
            ddof=0
        )
    )

    recent_mean = float(
        np.mean(recent_values)
    )

    current_value = float(
        recent_values[-1]
    )

    lower_reference = float(
        np.percentile(
            historical_values,
            5
        )
    )

    upper_reference = float(
        np.percentile(
            historical_values,
            95
        )
    )

    mean_change = (
        recent_mean - historical_mean
    )

    if abs(historical_mean) > 1e-12:

        mean_change_percentage = (
            mean_change
            / abs(historical_mean)
            * 100
        )

    else:

        mean_change_percentage = None

    if historical_std > 1e-12:

        current_z_score = (
            current_value - historical_mean
        ) / historical_std

        recent_mean_standardized_shift = (
            recent_mean - historical_mean
        ) / historical_std

    else:

        current_z_score = None

        recent_mean_standardized_shift = None

    below_reference = int(
        np.sum(
            recent_values < lower_reference
        )
    )

    above_reference = int(
        np.sum(
            recent_values > upper_reference
        )
    )

    outside_count = (
        below_reference + above_reference
    )

    outside_percentage = (
        outside_count
        / len(recent_values)
        * 100
    )

    if current_value < lower_reference:

        current_position = (
            "below_historical_reference"
        )

    elif current_value > upper_reference:

        current_position = (
            "above_historical_reference"
        )

    else:

        current_position = (
            "within_historical_reference"
        )

    return {
        "sensor": sensor,

        "historical_mean":
            round_value(historical_mean),

        "historical_standard_deviation":
            round_value(historical_std),

        "historical_5th_percentile":
            round_value(lower_reference),

        "historical_95th_percentile":
            round_value(upper_reference),

        "recent_mean":
            round_value(recent_mean),

        "current_value":
            round_value(current_value),

        "recent_mean_absolute_change":
            round_value(mean_change),

        "recent_mean_percentage_change":
            round_value(mean_change_percentage),

        "current_z_score":
            round_value(current_z_score),

        "recent_mean_standardized_shift":
            round_value(
                recent_mean_standardized_shift
            ),

        "current_reference_position":
            current_position,

        "recent_readings_below_reference":
            below_reference,

        "recent_readings_above_reference":
            above_reference,

        "recent_readings_outside_reference":
            outside_count,

        "recent_readings_outside_percentage":
            round_value(outside_percentage)
    }


# ============================================================
# 3. MACHINE BASELINE COMPARISON TOOL
# ============================================================

def compare_machine_baseline(
    machine_id: int,
    timestamp: str,
    baseline_days: int = 30,
    recent_hours: int = 24,
    sensor: str = "all",
    *,
    as_of: str
) -> dict:

    """
    Compare recent sensor observations against
    a separate historical reference window.

    Historical observations never overlap
    the recent observation window.
    """

    start = time.perf_counter()

    try:

        request_time, simulation_time = (
            validate_request(
                machine_id,
                timestamp,
                as_of
            )
        )

        validate_integer(
            baseline_days,
            1,
            MAX_BASELINE_DAYS,
            "baseline_days"
        )

        validate_integer(
            recent_hours,
            2,
            MAX_RECENT_HOURS,
            "recent_hours"
        )

        if sensor == "all":

            selected_sensors = SENSORS.copy()

        elif sensor in SENSORS:

            selected_sensors = [sensor]

        else:

            raise ValueError(
                "Sensor must be all, volt, rotate, "
                "pressure or vibration."
            )

        recent_start = (
            request_time
            - pd.Timedelta(
                hours=recent_hours - 1
            )
        )

        baseline_end = (
            recent_start
            - pd.Timedelta(hours=1)
        )

        baseline_hours = baseline_days * 24

        baseline_start = (
            baseline_end
            - pd.Timedelta(
                hours=baseline_hours - 1
            )
        )

        historical = read_telemetry(
            machine_id,
            baseline_start,
            baseline_end
        )

        recent = read_telemetry(
            machine_id,
            recent_start,
            request_time
        )

        if historical.empty:

            raise ValueError(
                "Historical baseline is unavailable."
            )

        if recent.empty:

            raise ValueError(
                "Recent telemetry is unavailable."
            )

        historical_coverage = (
            check_hourly_coverage(
                historical,
                baseline_start,
                baseline_hours
            )
        )

        recent_coverage = (
            check_hourly_coverage(
                recent,
                recent_start,
                recent_hours
            )
        )

        coverage_ratio = (
            historical_coverage[
                "coverage_percentage"
            ] / 100
        )

        if coverage_ratio < MIN_BASELINE_COVERAGE:

            raise ValueError(
                "Historical baseline coverage "
                "is below 90 percent."
            )

        if not recent_coverage["complete_window"]:

            raise ValueError(
                "Recent sensor window is incomplete."
            )

        if historical_coverage[
            "unexpected_observations"
        ] > 0:

            raise ValueError(
                "Unexpected baseline timestamps."
            )

        if (
            historical["datetime"].max()
            >= recent["datetime"].min()
        ):

            raise ValueError(
                "Historical and recent windows overlap."
            )

        comparisons = {}

        for selected_sensor in selected_sensors:

            comparisons[selected_sensor] = (
                compare_sensor_statistics(
                    historical,
                    recent,
                    selected_sensor
                )
            )

        outside_reference_sensors = [
            name

            for name, result
            in comparisons.items()

            if result[
                "current_reference_position"
            ] != "within_historical_reference"
        ]

        return {
            "status": "success",

            "tool": "compare_machine_baseline",

            "machine_id": machine_id,

            "timestamp": str(request_time),

            "simulation_time": str(
                simulation_time
            ),

            "baseline_start": str(baseline_start),

            "baseline_end": str(baseline_end),

            "recent_start": str(recent_start),

            "recent_end": str(request_time),

            "baseline_days": baseline_days,

            "recent_hours": recent_hours,

            "baseline_coverage":
                historical_coverage,

            "recent_coverage":
                recent_coverage,

            "reference_method": (
                "Historical 5th and 95th percentiles"
            ),

            "sensor_comparisons":
                comparisons,

            "sensors_currently_outside_reference":
                outside_reference_sensors,

            "limitations": [
                "Historical reference ranges are not "
                "certified safe operating limits.",

                "Historical observations may include "
                "degraded operating conditions.",

                "Outside-reference readings are not "
                "confirmed component faults.",

                "Standardized shifts are descriptive "
                "and are not statistical significance tests.",

                "The reference window uses only "
                "information available before "
                "the recent observation window."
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

            "tool": "compare_machine_baseline",

            "machine_id": machine_id,

            "timestamp": str(timestamp),

            "error_type": type(error).__name__,

            "message": str(error)
        }


# ============================================================
# 4. VALIDATE SIMULATED SOURCE AVAILABILITY
# ============================================================

def normalize_source_availability(
    source_availability
):

    availability = {
        source: True
        for source in DATA_SOURCES
    }

    if source_availability is None:

        return availability

    if not isinstance(
        source_availability,
        dict
    ):

        raise ValueError(
            "source_availability must be a dictionary."
        )

    for source, available in (
        source_availability.items()
    ):

        if source not in DATA_SOURCES:

            raise ValueError(
                f"Unknown data source: {source}"
            )

        if not isinstance(available, bool):

            raise ValueError(
                "Source availability values "
                "must be boolean."
            )

        availability[source] = available

    return availability


# ============================================================
# 5. DATA QUALITY VALIDATION TOOL
# ============================================================

def validate_sensor_data(
    machine_id: int,
    timestamp: str,
    *,
    as_of: str,
    source_availability: dict | None = None
) -> dict:

    """
    Check historical telemetry coverage and
    feature availability.

    source_availability is supplied by the
    trusted simulation environment.

    False means the source is deliberately
    unavailable in the simulated scenario.
    """

    start = time.perf_counter()

    try:

        request_time, simulation_time = (
            validate_request(
                machine_id,
                timestamp,
                as_of
            )
        )

        availability = (
            normalize_source_availability(
                source_availability
            )
        )

        source_checks = {}

        for source in DATA_SOURCES:

            source_checks[source] = {
                "available_in_scenario":
                    availability[source],

                "usable": False,

                "status": (
                    "not_checked"
                    if availability[source]
                    else "simulated_unavailable"
                )
            }

        # ----------------------------------------------------
        # CHECK TELEMETRY
        # ----------------------------------------------------

        telemetry_coverage = None

        if availability["telemetry"]:

            try:

                telemetry_start = (
                    request_time
                    - pd.Timedelta(
                        hours=REQUIRED_SENSOR_HOURS - 1
                    )
                )

                telemetry = read_telemetry(
                    machine_id,
                    telemetry_start,
                    request_time
                )

                telemetry_coverage = (
                    check_hourly_coverage(
                        telemetry,
                        telemetry_start,
                        REQUIRED_SENSOR_HOURS
                    )
                )

                usable = telemetry_coverage[
                    "complete_window"
                ]

                source_checks["telemetry"].update({
                    "usable": bool(usable),

                    "status": (
                        "valid"
                        if usable
                        else "incomplete"
                    ),

                    "coverage":
                        telemetry_coverage
                })

            except Exception as error:

                source_checks["telemetry"].update({
                    "usable": False,

                    "status": "read_error",

                    "message": str(error)
                })

        # ----------------------------------------------------
        # CHECK MACHINE METADATA
        # ----------------------------------------------------

        if availability["metadata"]:

            try:

                metadata = get_machine_metadata(
                    machine_id
                )

                valid_metadata = (
                    metadata["machine_age_years"] >= 0

                    and metadata["machine_model"]
                    in [
                        "model1",
                        "model2",
                        "model3",
                        "model4"
                    ]
                )

                source_checks["metadata"].update({
                    "usable":
                        bool(valid_metadata),

                    "status": (
                        "valid"
                        if valid_metadata
                        else "invalid"
                    )
                })

            except Exception as error:

                source_checks["metadata"].update({
                    "usable": False,

                    "status": "read_error",

                    "message": str(error)
                })

        # ----------------------------------------------------
        # CHECK ERROR RECORDS
        # ----------------------------------------------------

        if availability["errors"]:

            if source_checks["metadata"]["usable"]:

                errors = get_error_history(
                    machine_id=machine_id,

                    timestamp=str(request_time),

                    lookback_hours=48,

                    as_of=str(simulation_time)
                )

                success = (
                    errors["status"] == "success"
                )

                source_checks["errors"].update({
                    "usable": success,

                    "status": (
                        "readable"
                        if success
                        else "read_error"
                    ),

                    "recorded_errors": errors.get(
                        "total_error_events"
                    ),

                    "logging_completeness_verified":
                        False
                })

                if not success:

                    source_checks["errors"][
                        "message"
                    ] = errors["message"]

            else:

                source_checks["errors"].update({
                    "usable": False,

                    "status": (
                        "not_checked_metadata_unavailable"
                    )
                })

        # ----------------------------------------------------
        # CHECK MAINTENANCE RECORDS
        # ----------------------------------------------------

        if availability["maintenance"]:

            if source_checks["metadata"]["usable"]:

                maintenance = (
                    get_maintenance_history(
                        machine_id=machine_id,

                        timestamp=str(request_time),

                        lookback_days=90,

                        as_of=str(simulation_time)
                    )
                )

                success = (
                    maintenance["status"]
                    == "success"
                )

                source_checks["maintenance"].update({
                    "usable": success,

                    "status": (
                        "readable"
                        if success
                        else "read_error"
                    ),

                    "recorded_replacements":
                        maintenance.get(
                            "total_recorded_replacements"
                        )
                })

                if not success:

                    source_checks["maintenance"][
                        "message"
                    ] = maintenance["message"]

            else:

                source_checks["maintenance"].update({
                    "usable": False,

                    "status": (
                        "not_checked_metadata_unavailable"
                    )
                })

        # ----------------------------------------------------
        # CHECK ELIGIBLE MODEL CONFIGURATIONS
        # ----------------------------------------------------

        configuration_checks = {}

        eligible_configurations = []

        for configuration, requirements in (
            CONFIGURATION_REQUIREMENTS.items()
        ):

            missing_sources = [
                source

                for source in requirements

                if not source_checks[source]["usable"]
            ]

            if missing_sources:

                configuration_checks[
                    configuration
                ] = {
                    "eligible": False,

                    "missing_or_unusable_sources":
                        missing_sources,

                    "feature_row_valid": None
                }

                continue

            try:

                features = get_machine_features(
                    machine_id,
                    request_time,
                    configuration
                )

                configuration_checks[
                    configuration
                ] = {
                    "eligible": True,

                    "missing_or_unusable_sources": [],

                    "feature_row_valid": True,

                    "feature_count":
                        int(features.shape[1])
                }

                eligible_configurations.append(
                    configuration
                )

            except Exception as error:

                configuration_checks[
                    configuration
                ] = {
                    "eligible": False,

                    "missing_or_unusable_sources": [],

                    "feature_row_valid": False,

                    "message": str(error)
                }

        recommended_configuration = (
            eligible_configurations[0]

            if eligible_configurations
            else None
        )

        if recommended_configuration == "A_full":

            quality_status = "complete"

        elif recommended_configuration == "B_no_errors":

            quality_status = "degraded"

        elif recommended_configuration == "C_sensors_only":

            quality_status = "screening_only"

        else:

            quality_status = "prediction_blocked"

        return {
            "status": "success",

            "tool": "validate_sensor_data",

            "machine_id": machine_id,

            "timestamp": str(request_time),

            "simulation_time": str(simulation_time),

            "data_quality_status":
                quality_status,

            "prediction_allowed": bool(
                eligible_configurations
            ),

            "source_checks":
                source_checks,

            "configuration_checks":
                configuration_checks,

            "eligible_configurations":
                eligible_configurations,

            "recommended_configuration":
                recommended_configuration,

            "screening_only": (
                recommended_configuration
                == "C_sensors_only"
            ),

            "simulated_unavailable_sources": [
                source

                for source, available
                in availability.items()

                if not available
            ],

            "limitations": [
                "Source availability flags represent "
                "controlled simulation conditions.",

                "Readable error records do not prove "
                "complete logging coverage.",

                "Zero recorded errors is different "
                "from unavailable error history.",

                "Feature rows are precomputed from "
                "historical dataset observations.",

                "Sensor-only predictions are for "
                "preliminary screening.",

                "The trusted orchestration layer "
                "must enforce source restrictions "
                "on subsequent tool calls."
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

            "tool": "validate_sensor_data",

            "machine_id": machine_id,

            "timestamp": str(timestamp),

            "prediction_allowed": False,

            "error_type": type(error).__name__,

            "message": str(error)
        }


# ============================================================
# 6. TEST THE VALIDATION TOOLS
# ============================================================

def run_demo(
    machine_id=25,
    timestamp="2015-11-15 10:00:00"
):

    print("=" * 70)

    print(
        "MaintAI - Baseline and Data Quality Tools"
    )

    print("=" * 70)

    # Test baseline comparison.

    print("\nTEST 1: ALL SENSOR BASELINE COMPARISON")

    baseline = compare_machine_baseline(
        machine_id=machine_id,

        timestamp=timestamp,

        baseline_days=30,

        recent_hours=24,

        sensor="all",

        as_of=timestamp
    )

    print(
        json.dumps(
            baseline,
            indent=4,
            allow_nan=False
        )
    )

    # Test sensor-specific comparison.

    print("\nTEST 2: VIBRATION BASELINE COMPARISON")

    vibration_baseline = (
        compare_machine_baseline(
            machine_id=machine_id,

            timestamp=timestamp,

            baseline_days=30,

            recent_hours=24,

            sensor="vibration",

            as_of=timestamp
        )
    )

    print(
        json.dumps(
            vibration_baseline,
            indent=4,
            allow_nan=False
        )
    )

    # Test different information availability scenarios.

    scenarios = {
        "complete_data": {},

        "errors_unavailable": {
            "errors": False
        },

        "maintenance_unavailable": {
            "maintenance": False
        },

        "metadata_unavailable": {
            "metadata": False
        },

        "sensors_only": {
            "errors": False,

            "maintenance": False,

            "metadata": False
        },

        "telemetry_unavailable": {
            "telemetry": False
        }
    }

    quality_results = {}

    for name, availability in scenarios.items():

        print("\n" + "=" * 70)

        print(f"DATA QUALITY SCENARIO: {name}")

        print("=" * 70)

        result = validate_sensor_data(
            machine_id=machine_id,

            timestamp=timestamp,

            as_of=timestamp,

            source_availability=availability
        )

        quality_results[name] = result

        print(
            json.dumps(
                result,
                indent=4,
                allow_nan=False
            )
        )

    # Future timestamp restrictions.

    future_timestamp = str(
        pd.Timestamp(timestamp)
        + pd.Timedelta(hours=1)
    )

    future_baseline = compare_machine_baseline(
        machine_id=machine_id,

        timestamp=future_timestamp,

        as_of=timestamp
    )

    future_validation = validate_sensor_data(
        machine_id=machine_id,

        timestamp=future_timestamp,

        as_of=timestamp
    )

    # Invalid request tests.

    invalid_sensor = compare_machine_baseline(
        machine_id=machine_id,

        timestamp=timestamp,

        sensor="temperature",

        as_of=timestamp
    )

    invalid_baseline = compare_machine_baseline(
        machine_id=machine_id,

        timestamp=timestamp,

        baseline_days=1000,

        as_of=timestamp
    )

    invalid_source = validate_sensor_data(
        machine_id=machine_id,

        timestamp=timestamp,

        as_of=timestamp,

        source_availability={
            "unknown_source": False
        }
    )

    invalid_machine = validate_sensor_data(
        machine_id=999,

        timestamp=timestamp,

        as_of=timestamp
    )

    # Confirm that baseline and recent windows
    # do not overlap.

    windows_separate = False

    vibration_consistent = False

    if baseline["status"] == "success":

        windows_separate = (
            pd.Timestamp(
                baseline["baseline_end"]
            )

            < pd.Timestamp(
                baseline["recent_start"]
            )
        )

        if vibration_baseline[
            "status"
        ] == "success":

            vibration_consistent = (
                baseline[
                    "sensor_comparisons"
                ]["vibration"]

                == vibration_baseline[
                    "sensor_comparisons"
                ]["vibration"]
            )

    expected_configurations = {
        "complete_data":
            "A_full",

        "errors_unavailable":
            "B_no_errors",

        "maintenance_unavailable":
            "C_sensors_only",

        "metadata_unavailable":
            "C_sensors_only",

        "sensors_only":
            "C_sensors_only",

        "telemetry_unavailable":
            None
    }

    checks = {
        "All sensor baseline comparison": (
            baseline["status"] == "success"

            and len(
                baseline.get(
                    "sensor_comparisons",
                    {}
                )
            ) == 4
        ),

        "Vibration baseline comparison": (
            vibration_baseline["status"]
            == "success"

            and set(
                vibration_baseline.get(
                    "sensor_comparisons",
                    {}
                )
            ) == {"vibration"}
        ),

        "Non-overlapping historical windows":
            windows_separate,

        "Sensor comparison consistency":
            vibration_consistent,

        "Future baseline guard": (
            future_baseline["status"] == "error"

            and "Future data"
            in future_baseline["message"]
        ),

        "Future validation guard": (
            future_validation["status"] == "error"

            and "Future data"
            in future_validation["message"]
        ),

        "Invalid sensor guard": (
            invalid_sensor["status"] == "error"
        ),

        "Invalid baseline guard": (
            invalid_baseline["status"] == "error"
        ),

        "Invalid source guard": (
            invalid_source["status"] == "error"
        ),

        "Invalid machine prediction blocked": (
            invalid_machine.get(
                "prediction_allowed"
            ) is False
        )
    }

    for name, expected in (
        expected_configurations.items()
    ):

        result = quality_results[name]

        checks[
            f"Configuration selection: {name}"
        ] = (
            result["status"] == "success"

            and result.get(
                "recommended_configuration"
            ) == expected
        )

    checks["Unavailable telemetry blocks prediction"] = (

        quality_results[
            "telemetry_unavailable"
        ].get("prediction_allowed") is False
    )

    checks["Unavailable errors exclude full model"] = (

        "A_full" not in quality_results[
            "errors_unavailable"
        ].get(
            "eligible_configurations",
            []
        )
    )

    checks["Sensor-only screening restriction"] = (

        quality_results[
            "sensors_only"
        ].get("screening_only") is True
    )

    # --------------------------------------------------------
    # SAVE TEST REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("VALIDATION TOOL TEST SUMMARY")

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

        "machine_id": machine_id,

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

        "baseline_comparison":
            baseline,

        "vibration_baseline":
            vibration_baseline,

        "data_quality_scenarios":
            quality_results,

        "future_baseline_test":
            future_baseline,

        "future_validation_test":
            future_validation,

        "invalid_sensor_test":
            invalid_sensor,

        "invalid_baseline_test":
            invalid_baseline,

        "invalid_source_test":
            invalid_source,

        "invalid_machine_test":
            invalid_machine
    }

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        RESULT_DIR
        / "validation_tools_test.json"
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
            "\nVALIDATION TOOLS TEST "
            "COMPLETED SUCCESSFULLY"
        )

    else:

        print(
            "\nVALIDATION TOOLS TEST FAILED"
        )

        raise SystemExit(1)


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MaintAI validation tools test"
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
