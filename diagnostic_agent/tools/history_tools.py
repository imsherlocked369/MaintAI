
from pathlib import Path
import argparse
import json
import time

import pandas as pd

# Support execution both from the tools folder
# and as an imported project module.

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __package__:
    from .sensor_tools import (
        validate_request,
        get_machine_metadata
    )
else:
    from diagnostic_agent.tools.sensor_tools import (
        validate_request,
        get_machine_metadata
    )


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

ERROR_PATH = DATA_DIR / "errors.parquet"

MAINTENANCE_PATH = DATA_DIR / "maintenance.parquet"

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "diagnostic_tools"
)

ERROR_TYPES = [
    "error1",
    "error2",
    "error3",
    "error4",
    "error5"
]

COMPONENTS = [
    "comp1",
    "comp2",
    "comp3",
    "comp4"
]

MAX_ERROR_LOOKBACK_HOURS = 720

MAX_MAINTENANCE_LOOKBACK_DAYS = 365

MAX_RETURNED_EVENTS = 30


# ============================================================
# 1. VALIDATE LOOKBACK REQUEST
# ============================================================

def validate_lookback(value, maximum, name):

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= maximum
    ):

        raise ValueError(
            f"{name} must be an integer "
            f"between 1 and {maximum}."
        )


# ============================================================
# 2. READ HISTORICAL EVENTS
# ============================================================

def read_history(
    file_path,
    machine_id,
    category_column,
    allowed_categories,
    end_time,
    start_time=None
):

    if not file_path.exists():

        raise FileNotFoundError(
            f"Historical data unavailable: "
            f"{file_path.name}"
        )

    filters = [
        (
            "machineID",
            "==",
            machine_id
        ),

        (
            "datetime",
            "<=",
            end_time.to_pydatetime()
        )
    ]

    if start_time is not None:

        filters.append(
            (
                "datetime",
                ">",
                start_time.to_pydatetime()
            )
        )

    history = pd.read_parquet(
        file_path,

        columns=[
            "machineID",
            "datetime",
            category_column
        ],

        filters=filters,

        engine="pyarrow"
    )

    history["datetime"] = pd.to_datetime(
        history["datetime"]
    )

    history = history.sort_values(
        "datetime"
    ).reset_index(drop=True)

    if history.isna().any().any():

        raise ValueError(
            "Missing values in historical data."
        )

    if history.duplicated().any():

        raise ValueError(
            "Duplicate historical event records."
        )

    if not history.empty:

        if not (
            history["machineID"] == machine_id
        ).all():

            raise ValueError(
                "Incorrect machine records retrieved."
            )

        if history["datetime"].max() > end_time:

            raise ValueError(
                "Future historical event detected."
            )

        if start_time is not None:

            if history["datetime"].min() <= start_time:

                raise ValueError(
                    "Event outside requested window."
                )

        invalid_categories = (
            set(history[category_column].astype(str))
            - set(allowed_categories)
        )

        if invalid_categories:

            raise ValueError(
                f"Unknown categories: "
                f"{invalid_categories}"
            )

    return history


# ============================================================
# 3. FORMAT HISTORICAL EVENTS
# ============================================================

def format_events(
    history,
    category_column,
    request_time
):

    # Return the most recent records first.

    recent = history.sort_values(
        "datetime",
        ascending=False
    ).head(MAX_RETURNED_EVENTS)

    events = []

    for row in recent.itertuples(index=False):

        event_time = row.datetime

        hours_ago = (
            request_time - event_time
        ).total_seconds() / 3600

        events.append({
            "timestamp": str(event_time),

            category_column: str(
                getattr(row, category_column)
            ),

            "hours_ago": round(
                float(hours_ago),
                2
            )
        })

    return events


# ============================================================
# 4. ERROR HISTORY TOOL
# ============================================================

def get_error_history(
    machine_id: int,
    timestamp: str,
    lookback_hours: int = 48,
    error_type: str = "all",
    *,
    as_of: str
) -> dict:

    """
    Retrieve recorded error events in the interval:

    (timestamp - lookback_hours, timestamp]

    No events after the simulation clock are allowed.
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

        get_machine_metadata(machine_id)

        validate_lookback(
            lookback_hours,
            MAX_ERROR_LOOKBACK_HOURS,
            "lookback_hours"
        )

        if error_type not in (
            ["all"] + ERROR_TYPES
        ):

            raise ValueError(
                "error_type must be all or "
                "error1 through error5."
            )

        window_start = (
            request_time
            - pd.Timedelta(
                hours=lookback_hours
            )
        )

        history = read_history(
            file_path=ERROR_PATH,

            machine_id=machine_id,

            category_column="errorID",

            allowed_categories=ERROR_TYPES,

            end_time=request_time,

            start_time=window_start
        )

        if error_type != "all":

            history = history.loc[
                history["errorID"] == error_type
            ].copy()

            selected_errors = [error_type]

        else:

            selected_errors = ERROR_TYPES.copy()

        error_counts = {}

        error_details = {}

        for category in selected_errors:

            category_history = history.loc[
                history["errorID"] == category
            ]

            count = len(category_history)

            error_counts[category] = count

            if count > 0:

                latest = category_history[
                    "datetime"
                ].max()

                hours_since_latest = (
                    request_time - latest
                ).total_seconds() / 3600

                latest_timestamp = str(latest)

            else:

                hours_since_latest = None

                latest_timestamp = None

            error_details[category] = {
                "count": count,

                "repeated_in_window": count >= 2,

                "latest_error_timestamp":
                    latest_timestamp,

                "hours_since_latest_error": (
                    round(
                        float(hours_since_latest),
                        2
                    )
                    if hours_since_latest is not None
                    else None
                )
            }

        # Compare error frequencies during recent
        # and earlier portions of the window.

        midpoint = (
            window_start
            + (request_time - window_start) / 2
        )

        earlier_events = history.loc[
            history["datetime"] <= midpoint
        ]

        recent_events = history.loc[
            history["datetime"] > midpoint
        ]

        earlier_count = len(earlier_events)

        recent_count = len(recent_events)

        if recent_count > earlier_count:

            frequency_trend = "increasing"

        elif recent_count < earlier_count:

            frequency_trend = "decreasing"

        else:

            frequency_trend = "unchanged"

        repeated_errors = [
            category

            for category, count
            in error_counts.items()

            if count >= 2
        ]

        recent_records = format_events(
            history,
            "errorID",
            request_time
        )

        return {
            "status": "success",

            "tool": "get_error_history",

            "machine_id": machine_id,

            "timestamp": str(request_time),

            "simulation_time": str(
                simulation_time
            ),

            "window_start_exclusive":
                str(window_start),

            "window_end_inclusive":
                str(request_time),

            "lookback_hours": lookback_hours,

            "error_filter": error_type,

            "total_error_events": len(history),

            "error_counts": error_counts,

            "error_details": error_details,

            "repeated_error_types":
                repeated_errors,

            "frequency_comparison": {
                "earlier_half_count":
                    earlier_count,

                "recent_half_count":
                    recent_count,

                "trend_direction":
                    frequency_trend
            },

            "recent_events": recent_records,

            "returned_event_count":
                len(recent_records),

            "events_truncated": (
                len(history)
                > MAX_RETURNED_EVENTS
            ),

            "data_source": "errors.parquet",

            "limitations": [
                "Error identifiers are categorical "
                "and have no verified physical definitions.",

                "Error identifiers do not indicate "
                "a verified severity ranking.",

                "No recorded errors does not guarantee "
                "that no errors occurred.",

                "Frequency trends are descriptive "
                "and are not statistical anomaly tests.",

                "Successful file access does not prove "
                "complete error logging coverage."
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

            "tool": "get_error_history",

            "machine_id": machine_id,

            "timestamp": str(timestamp),

            "error_type": type(error).__name__,

            "message": str(error)
        }


# ============================================================
# 5. MAINTENANCE HISTORY TOOL
# ============================================================

def get_maintenance_history(
    machine_id: int,
    timestamp: str,
    lookback_days: int = 90,
    component: str = "all",
    *,
    as_of: str
) -> dict:

    """
    Retrieve component replacement records.

    Recent replacement counts use the requested
    lookback window.

    Time since the latest replacement uses all
    available historical records up to the
    requested timestamp.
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

        get_machine_metadata(machine_id)

        validate_lookback(
            lookback_days,
            MAX_MAINTENANCE_LOOKBACK_DAYS,
            "lookback_days"
        )

        if component not in (
            ["all"] + COMPONENTS
        ):

            raise ValueError(
                "component must be all or "
                "comp1 through comp4."
            )

        window_start = (
            request_time
            - pd.Timedelta(
                days=lookback_days
            )
        )

        # Retrieve all available past maintenance
        # records to identify the latest replacement,
        # even if it is outside the requested window.

        history = read_history(
            file_path=MAINTENANCE_PATH,

            machine_id=machine_id,

            category_column="comp",

            allowed_categories=COMPONENTS,

            end_time=request_time
        )

        if component != "all":

            history = history.loc[
                history["comp"] == component
            ].copy()

            selected_components = [component]

        else:

            selected_components = COMPONENTS.copy()

        recent_history = history.loc[
            history["datetime"] > window_start
        ].copy()

        replacement_counts = {}

        component_details = {}

        for category in selected_components:

            all_component_records = history.loc[
                history["comp"] == category
            ]

            recent_component_records = (
                recent_history.loc[
                    recent_history["comp"] == category
                ]
            )

            replacement_counts[category] = len(
                recent_component_records
            )

            if not all_component_records.empty:

                latest = all_component_records[
                    "datetime"
                ].max()

                elapsed_hours = (
                    request_time - latest
                ).total_seconds() / 3600

                elapsed_days = elapsed_hours / 24

                replacement_known = True

                latest_timestamp = str(latest)

                within_window = bool(
                    latest > window_start
                )

            else:

                elapsed_hours = None

                elapsed_days = None

                replacement_known = False

                latest_timestamp = None

                within_window = False

            # Historical intervals between replacements.
            # These are descriptive statistics only.

            intervals = (
                all_component_records["datetime"]
                .sort_values()
                .diff()
                .dropna()
                .dt.total_seconds()
                / 86400
            )

            mean_interval = (
                round(
                    float(intervals.mean()),
                    2
                )
                if len(intervals) > 0
                else None
            )

            component_details[category] = {
                "replacements_in_window": len(
                    recent_component_records
                ),

                "total_recorded_replacements": len(
                    all_component_records
                ),

                "latest_replacement_known":
                    replacement_known,

                "latest_replacement_timestamp":
                    latest_timestamp,

                "latest_replacement_within_window":
                    within_window,

                "hours_since_latest_replacement": (
                    round(
                        float(elapsed_hours),
                        2
                    )
                    if elapsed_hours is not None
                    else None
                ),

                "days_since_latest_replacement": (
                    round(
                        float(elapsed_days),
                        2
                    )
                    if elapsed_days is not None
                    else None
                ),

                "observed_replacement_intervals":
                    len(intervals),

                "mean_recorded_replacement_interval_days":
                    mean_interval
            }

        recent_records = format_events(
            recent_history,
            "comp",
            request_time
        )

        return {
            "status": "success",

            "tool": "get_maintenance_history",

            "machine_id": machine_id,

            "timestamp": str(request_time),

            "simulation_time": str(
                simulation_time
            ),

            "window_start_exclusive":
                str(window_start),

            "window_end_inclusive":
                str(request_time),

            "lookback_days": lookback_days,

            "component_filter": component,

            "total_replacements_in_window":
                len(recent_history),

            "total_recorded_replacements":
                len(history),

            "replacement_counts":
                replacement_counts,

            "component_details":
                component_details,

            "recent_events":
                recent_records,

            "returned_event_count":
                len(recent_records),

            "events_truncated": (
                len(recent_history)
                > MAX_RETURNED_EVENTS
            ),

            "data_source": "maintenance.parquet",

            "limitations": [
                "Recorded replacements do not establish "
                "the physical condition of a component.",

                "No recorded replacement means the "
                "replacement history is unknown.",

                "Replacement intervals are historical "
                "observations, not recommended service intervals.",

                "Maintenance records do not necessarily "
                "identify the reason for replacement.",

                "Time since replacement is not a "
                "remaining useful life estimate."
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

            "tool": "get_maintenance_history",

            "machine_id": machine_id,

            "timestamp": str(timestamp),

            "error_type": type(error).__name__,

            "message": str(error)
        }


# ============================================================
# 6. TEST THE HISTORY TOOLS
# ============================================================

def run_demo(
    machine_id=25,
    timestamp="2015-11-15 10:00:00"
):

    print("=" * 70)
    print("MaintAI - Historical Investigation Tools")
    print("=" * 70)

    # Test 1: Retrieve all recent errors.

    print("\nTEST 1: ALL ERROR HISTORY")

    error_history = get_error_history(
        machine_id=machine_id,
        timestamp=timestamp,
        lookback_hours=168,
        as_of=timestamp
    )

    print(
        json.dumps(
            error_history,
            indent=4,
            allow_nan=False
        )
    )

    # Test 2: Retrieve a particular error type.

    print("\nTEST 2: ERROR5 HISTORY")

    error5_history = get_error_history(
        machine_id=machine_id,
        timestamp=timestamp,
        lookback_hours=168,
        error_type="error5",
        as_of=timestamp
    )

    print(
        json.dumps(
            error5_history,
            indent=4,
            allow_nan=False
        )
    )

    # Test 3: Retrieve maintenance history.

    print("\nTEST 3: ALL MAINTENANCE HISTORY")

    maintenance_history = (
        get_maintenance_history(
            machine_id=machine_id,
            timestamp=timestamp,
            lookback_days=90,
            as_of=timestamp
        )
    )

    print(
        json.dumps(
            maintenance_history,
            indent=4,
            allow_nan=False
        )
    )

    # Test 4: Retrieve component-specific history.

    print("\nTEST 4: COMPONENT 4 HISTORY")

    comp4_history = get_maintenance_history(
        machine_id=machine_id,
        timestamp=timestamp,
        lookback_days=90,
        component="comp4",
        as_of=timestamp
    )

    print(
        json.dumps(
            comp4_history,
            indent=4,
            allow_nan=False
        )
    )

    # Test future timestamp restrictions.

    future_timestamp = str(
        pd.Timestamp(timestamp)
        + pd.Timedelta(hours=1)
    )

    future_error_test = get_error_history(
        machine_id=machine_id,
        timestamp=future_timestamp,
        as_of=timestamp
    )

    future_maintenance_test = (
        get_maintenance_history(
            machine_id=machine_id,
            timestamp=future_timestamp,
            as_of=timestamp
        )
    )

    # Test invalid parameters.

    invalid_machine_test = get_error_history(
        machine_id=999,
        timestamp=timestamp,
        as_of=timestamp
    )

    invalid_error_test = get_error_history(
        machine_id=machine_id,
        timestamp=timestamp,
        error_type="error99",
        as_of=timestamp
    )

    invalid_component_test = (
        get_maintenance_history(
            machine_id=machine_id,
            timestamp=timestamp,
            component="comp99",
            as_of=timestamp
        )
    )

    invalid_lookback_test = get_error_history(
        machine_id=machine_id,
        timestamp=timestamp,
        lookback_hours=1000,
        as_of=timestamp
    )

    invalid_maintenance_lookback_test = (
        get_maintenance_history(
            machine_id=machine_id,
            timestamp=timestamp,
            lookback_days=500,
            as_of=timestamp
        )
    )

    # Verify error count consistency.

    error_counts_consistent = False

    error_filter_consistent = False

    if error_history["status"] == "success":

        error_counts_consistent = (
            sum(
                error_history[
                    "error_counts"
                ].values()
            )
            == error_history["total_error_events"]
        )

        if error5_history["status"] == "success":

            error_filter_consistent = (
                error_history["error_counts"]["error5"]
                == error5_history["total_error_events"]
            )

    # Verify maintenance record consistency.

    maintenance_counts_consistent = False

    component_filter_consistent = False

    if maintenance_history["status"] == "success":

        maintenance_counts_consistent = (
            sum(
                maintenance_history[
                    "replacement_counts"
                ].values()
            )
            == maintenance_history[
                "total_replacements_in_window"
            ]
        )

        if comp4_history["status"] == "success":

            component_filter_consistent = (
                maintenance_history[
                    "component_details"
                ]["comp4"]

                == comp4_history[
                    "component_details"
                ]["comp4"]
            )

    # Verify reported event timestamps.

    timestamp_checks = True

    for result in [
        error_history,
        error5_history,
        maintenance_history,
        comp4_history
    ]:

        if result["status"] != "success":

            timestamp_checks = False

            continue

        for event in result["recent_events"]:

            if (
                pd.Timestamp(event["timestamp"])
                > pd.Timestamp(timestamp)
            ):

                timestamp_checks = False

    checks = {
        "Error history retrieval": (
            error_history["status"] == "success"
        ),

        "Error-specific retrieval": (
            error5_history["status"] == "success"
        ),

        "Maintenance history retrieval": (
            maintenance_history["status"] == "success"
        ),

        "Component-specific retrieval": (
            comp4_history["status"] == "success"
        ),

        "Future error history guard": (
            future_error_test["status"] == "error"
            and "Future data"
            in future_error_test["message"]
        ),

        "Future maintenance guard": (
            future_maintenance_test["status"] == "error"
            and "Future data"
            in future_maintenance_test["message"]
        ),

        "Invalid machine guard": (
            invalid_machine_test["status"] == "error"
            and "does not exist"
            in invalid_machine_test["message"]
        ),

        "Invalid error guard": (
            invalid_error_test["status"] == "error"
            and "error_type must be"
            in invalid_error_test["message"]
        ),

        "Invalid component guard": (
            invalid_component_test["status"] == "error"
            and "component must be"
            in invalid_component_test["message"]
        ),

        "Invalid error lookback guard": (
            invalid_lookback_test["status"] == "error"
            and "lookback_hours must be"
            in invalid_lookback_test["message"]
        ),

        "Invalid maintenance lookback guard": (
            invalid_maintenance_lookback_test[
                "status"
            ] == "error"

            and "lookback_days must be"
            in invalid_maintenance_lookback_test[
                "message"
            ]
        ),

        "Error count consistency":
            error_counts_consistent,

        "Error filter consistency":
            error_filter_consistent,

        "Maintenance count consistency":
            maintenance_counts_consistent,

        "Component filter consistency":
            component_filter_consistent,

        "Historical timestamp consistency":
            timestamp_checks
    }

    print("\n" + "=" * 70)

    print("HISTORY TOOL TEST SUMMARY")

    print("=" * 70)

    for name, passed in checks.items():

        status = "PASSED" if passed else "FAILED"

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

        "error_history": error_history,

        "error5_history": error5_history,

        "maintenance_history":
            maintenance_history,

        "comp4_history": comp4_history,

        "future_error_test":
            future_error_test,

        "future_maintenance_test":
            future_maintenance_test,

        "invalid_machine_test":
            invalid_machine_test,

        "invalid_error_test":
            invalid_error_test,

        "invalid_component_test":
            invalid_component_test,

        "invalid_lookback_test":
            invalid_lookback_test,

        "invalid_maintenance_lookback_test":
            invalid_maintenance_lookback_test
    }

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        RESULT_DIR
        / "history_tools_test.json"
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
            "\nHISTORY TOOLS TEST "
            "COMPLETED SUCCESSFULLY"
        )

    else:

        print("\nHISTORY TOOLS TEST FAILED")

        raise SystemExit(1)


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MaintAI history tools test"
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

