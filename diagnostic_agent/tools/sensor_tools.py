
from pathlib import Path
from functools import lru_cache
import argparse
import json
import time

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

TELEMETRY_PATH = DATA_DIR / "telemetry.parquet"

MACHINES_PATH = DATA_DIR / "machines.parquet"

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "diagnostic_tools"
)

SENSORS = [
    "volt",
    "rotate",
    "pressure",
    "vibration"
]

SENSOR_NAMES = {
    "volt": "Voltage",
    "rotate": "Rotation",
    "pressure": "Pressure",
    "vibration": "Vibration"
}

MAX_LOOKBACK_HOURS = 168


# ============================================================
# 1. VALIDATE INPUTS
# ============================================================

def validate_request(
    machine_id,
    timestamp,
    as_of
):

    if (
        isinstance(machine_id, bool)
        or not isinstance(machine_id, int)
        or machine_id <= 0
    ):

        raise ValueError(
            "machine_id must be a positive integer."
        )

    request_time = pd.Timestamp(timestamp)

    simulation_time = pd.Timestamp(as_of)

    if (
        pd.isna(request_time)
        or pd.isna(simulation_time)
    ):

        raise ValueError(
            "Invalid timestamp."
        )

    if (
        request_time.tzinfo is not None
        or simulation_time.tzinfo is not None
    ):

        raise ValueError(
            "Use timezone-naive dataset timestamps."
        )

    if request_time != request_time.floor("h"):

        raise ValueError(
            "Timestamp must be an exact hour."
        )

    if request_time > simulation_time:

        raise ValueError(
            "Future data requests are not allowed."
        )

    return request_time, simulation_time


# ============================================================
# 2. LOAD MACHINE METADATA
# ============================================================

@lru_cache(maxsize=1)
def load_machines():

    if not MACHINES_PATH.exists():

        raise FileNotFoundError(
            f"Missing file: {MACHINES_PATH}"
        )

    machines = pd.read_parquet(
        MACHINES_PATH,
        columns=[
            "machineID",
            "model",
            "age"
        ]
    )

    if machines["machineID"].duplicated().any():

        raise ValueError(
            "Duplicate machine identifiers."
        )

    return machines.set_index("machineID")


def get_machine_metadata(machine_id):

    machines = load_machines()

    if machine_id not in machines.index:

        raise ValueError(
            f"Machine {machine_id} does not exist."
        )

    machine = machines.loc[machine_id]

    return {
        "machine_id": machine_id,

        "machine_model": str(
            machine["model"]
        ),

        "machine_age_years": int(
            machine["age"]
        )
    }


# ============================================================
# 3. READ HISTORICAL TELEMETRY
# ============================================================

def read_telemetry(
    machine_id,
    start_time,
    end_time
):

    if not TELEMETRY_PATH.exists():

        raise FileNotFoundError(
            f"Missing file: {TELEMETRY_PATH}"
        )

    telemetry = pd.read_parquet(
        TELEMETRY_PATH,

        columns=[
            "machineID",
            "datetime"
        ] + SENSORS,

        filters=[
            (
                "machineID",
                "==",
                machine_id
            ),

            (
                "datetime",
                ">=",
                start_time.to_pydatetime()
            ),

            (
                "datetime",
                "<=",
                end_time.to_pydatetime()
            )
        ],

        engine="pyarrow"
    )

    telemetry["datetime"] = pd.to_datetime(
        telemetry["datetime"]
    )

    telemetry = telemetry.sort_values(
        "datetime"
    ).reset_index(drop=True)

    if telemetry["datetime"].duplicated().any():

        raise ValueError(
            "Duplicate telemetry timestamps."
        )

    if not telemetry.empty:

        if not (
            telemetry["machineID"] == machine_id
        ).all():

            raise ValueError(
                "Retrieved incorrect machine data."
            )

        if (
            telemetry["datetime"].min() < start_time
            or telemetry["datetime"].max() > end_time
        ):

            raise ValueError(
                "Telemetry outside requested interval."
            )

        values = telemetry[SENSORS].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():

            raise ValueError(
                "Missing or non-finite sensor readings."
            )

    return telemetry


# ============================================================
# 4. MACHINE STATUS TOOL
# ============================================================

def get_machine_status(
    machine_id: int,
    timestamp: str,
    *,
    as_of: str
) -> dict:

    """
    Retrieve machine metadata and sensor readings
    at an exact historical timestamp.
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

        metadata = get_machine_metadata(
            machine_id
        )

        telemetry = read_telemetry(
            machine_id,
            request_time,
            request_time
        )

        if len(telemetry) != 1:

            raise ValueError(
                "No unique telemetry record found "
                "at the requested timestamp."
            )

        current = telemetry.iloc[0]

        readings = {
            sensor: round(
                float(current[sensor]),
                4
            )

            for sensor in SENSORS
        }

        return {
            "status": "success",

            "tool": "get_machine_status",

            "machine_id": machine_id,

            "timestamp": str(request_time),

            "simulation_time": str(
                simulation_time
            ),

            "machine_model":
                metadata["machine_model"],

            "machine_age_years":
                metadata["machine_age_years"],

            "current_sensor_readings":
                readings,

            "available_sensors": SENSORS.copy(),

            "sensor_data_complete": True,

            "limitations": [
                "Sensor readings use the original "
                "dataset measurement scale.",

                "Current readings alone cannot "
                "establish machine health.",

                "Machine metadata is treated as static "
                "in the dataset replay."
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

            "tool": "get_machine_status",

            "machine_id": machine_id,

            "timestamp": str(timestamp),

            "error_type": type(error).__name__,

            "message": str(error)
        }


# ============================================================
# 5. ANALYZE ONE SENSOR
# ============================================================

def calculate_sensor_statistics(
    telemetry,
    sensor
):

    values = telemetry[sensor].to_numpy(
        dtype=float
    )

    timestamps = telemetry["datetime"]

    elapsed_hours = (
        timestamps - timestamps.iloc[0]
    ).dt.total_seconds().to_numpy() / 3600

    first_value = float(values[0])

    last_value = float(values[-1])

    absolute_change = (
        last_value - first_value
    )

    mean_value = float(
        np.mean(values)
    )

    standard_deviation = float(
        np.std(values, ddof=0)
    )

    if abs(first_value) > 1e-12:

        percentage_change = (
            absolute_change
            / abs(first_value)
            * 100
        )

    else:

        percentage_change = None

    # Linear regression describes the overall
    # historical trend in sensor readings.

    if (
        len(values) >= 2
        and elapsed_hours[-1] > 0
    ):

        slope = float(
            np.polyfit(
                elapsed_hours,
                values,
                deg=1
            )[0]
        )

        fitted_change = (
            slope * elapsed_hours[-1]
        )

        if fitted_change > 0:

            trend = "increasing"

        elif fitted_change < 0:

            trend = "decreasing"

        else:

            trend = "flat"

    else:

        slope = None

        fitted_change = None

        trend = "insufficient_data"

    # Compare the first and second portions
    # of the requested historical window.

    middle = len(values) // 2

    if middle > 0:

        first_half_mean = float(
            np.mean(values[:middle])
        )

        second_half_mean = float(
            np.mean(values[middle:])
        )

        half_mean_change = (
            second_half_mean
            - first_half_mean
        )

    else:

        first_half_mean = None

        second_half_mean = None

        half_mean_change = None

    def rounded(value):

        if value is None:
            return None

        return round(float(value), 4)

    return {
        "sensor": sensor,

        "sensor_name": SENSOR_NAMES[sensor],

        "observation_count": len(values),

        "first_value": rounded(first_value),

        "current_value": rounded(last_value),

        "mean": rounded(mean_value),

        "standard_deviation":
            rounded(standard_deviation),

        "minimum": rounded(np.min(values)),

        "maximum": rounded(np.max(values)),

        "median": rounded(np.median(values)),

        "absolute_change":
            rounded(absolute_change),

        "percentage_change":
            rounded(percentage_change),

        "linear_slope_per_hour":
            rounded(slope),

        "fitted_change_over_window":
            rounded(fitted_change),

        "trend_direction": trend,

        "first_half_mean":
            rounded(first_half_mean),

        "second_half_mean":
            rounded(second_half_mean),

        "half_mean_change":
            rounded(half_mean_change)
    }


# ============================================================
# 6. SENSOR TREND TOOL
# ============================================================

def get_sensor_trends(
    machine_id: int,
    timestamp: str,
    lookback_hours: int = 24,
    sensor: str = "all",
    *,
    as_of: str
) -> dict:

    """
    Analyze historical sensor readings using
    information available at the requested time.

    A lookback of 24 hours returns 24 hourly
    observations, including the current hour.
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

        if (
            isinstance(lookback_hours, bool)
            or not isinstance(lookback_hours, int)
            or not (
                2 <= lookback_hours
                <= MAX_LOOKBACK_HOURS
            )
        ):

            raise ValueError(
                "lookback_hours must be an integer "
                "between 2 and 168."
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

        window_start = (
            request_time
            - pd.Timedelta(
                hours=lookback_hours - 1
            )
        )

        telemetry = read_telemetry(
            machine_id,
            window_start,
            request_time
        )

        if telemetry.empty:

            raise ValueError(
                "No historical telemetry found."
            )

        expected_times = pd.date_range(
            start=window_start,
            periods=lookback_hours,
            freq="h"
        )

        actual_times = pd.DatetimeIndex(
            telemetry["datetime"]
        )

        missing_times = expected_times.difference(
            actual_times
        )

        coverage = (
            len(telemetry)
            / lookback_hours
        )

        complete_window = actual_times.equals(
            expected_times
        )

        current_available = (
            request_time in actual_times
        )

        if not current_available:

            raise ValueError(
                "Current-hour telemetry is unavailable."
            )

        if len(telemetry) < 2:

            raise ValueError(
                "Insufficient historical observations."
            )

        sensor_statistics = {}

        for selected_sensor in selected_sensors:

            sensor_statistics[selected_sensor] = (
                calculate_sensor_statistics(
                    telemetry,
                    selected_sensor
                )
            )

        # Include up to 12 representative
        # historical observations for the LLM.

        sample_count = min(
            12,
            len(telemetry)
        )

        sample_indices = np.unique(
            np.linspace(
                0,
                len(telemetry) - 1,
                sample_count,
                dtype=int
            )
        )

        observations = []

        for index in sample_indices:

            row = telemetry.iloc[index]

            observation = {
                "timestamp": str(
                    row["datetime"]
                )
            }

            for selected_sensor in selected_sensors:

                observation[selected_sensor] = (
                    round(
                        float(
                            row[selected_sensor]
                        ),
                        4
                    )
                )

            observations.append(observation)

        limitations = [
            "Trend direction is descriptive and "
            "does not establish an abnormal condition.",

            "An increasing or decreasing sensor trend "
            "does not establish a physical fault.",

            "Percentage change compares the first "
            "and last available observations.",

            "No certified operating limits "
            "are available in this dataset."
        ]

        if not complete_window:

            limitations.append(
                "Historical coverage is incomplete. "
                "Interpret calculated trends cautiously."
            )

        return {
            "status": "success",

            "tool": "get_sensor_trends",

            "machine_id": machine_id,

            "timestamp": str(request_time),

            "simulation_time": str(
                simulation_time
            ),

            "window_start": str(window_start),

            "window_end": str(request_time),

            "lookback_hours": lookback_hours,

            "expected_observations":
                lookback_hours,

            "available_observations":
                len(telemetry),

            "missing_observations":
                len(missing_times),

            "data_coverage_percentage": round(
                coverage * 100,
                2
            ),

            "complete_window": complete_window,

            "current_reading_available":
                current_available,

            "sensor_statistics":
                sensor_statistics,

            "sampled_observations":
                observations,

            "limitations": limitations,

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

            "tool": "get_sensor_trends",

            "machine_id": machine_id,

            "timestamp": str(timestamp),

            "error_type": type(error).__name__,

            "message": str(error)
        }


# ============================================================
# 7. TEST THE SENSOR TOOLS
# ============================================================

def run_demo(
    machine_id=25,
    timestamp="2015-11-15 10:00:00"
):

    print("=" * 70)

    print(
        "MaintAI - Machine Status and Sensor Tools"
    )

    print("=" * 70)

    # Test 1: Retrieve machine status.

    print("\nTEST 1: MACHINE STATUS")

    machine_status = get_machine_status(
        machine_id=machine_id,
        timestamp=timestamp,
        as_of=timestamp
    )

    print(
        json.dumps(
            machine_status,
            indent=4,
            allow_nan=False
        )
    )

    # Test 2: Analyze all four sensors.

    print("\nTEST 2: ALL SENSOR TRENDS")

    all_sensor_trends = get_sensor_trends(
        machine_id=machine_id,
        timestamp=timestamp,
        lookback_hours=24,
        sensor="all",
        as_of=timestamp
    )

    print(
        json.dumps(
            all_sensor_trends,
            indent=4,
            allow_nan=False
        )
    )

    # Test 3: Investigate vibration over 48 hours.

    print("\nTEST 3: VIBRATION TRENDS")

    vibration_trends = get_sensor_trends(
        machine_id=machine_id,
        timestamp=timestamp,
        lookback_hours=48,
        sensor="vibration",
        as_of=timestamp
    )

    print(
        json.dumps(
            vibration_trends,
            indent=4,
            allow_nan=False
        )
    )

    # Test 4: Prevent future data access.

    future_timestamp = str(
        pd.Timestamp(timestamp)
        + pd.Timedelta(hours=1)
    )

    future_status_test = get_machine_status(
        machine_id=machine_id,
        timestamp=future_timestamp,
        as_of=timestamp
    )

    future_trend_test = get_sensor_trends(
        machine_id=machine_id,
        timestamp=future_timestamp,
        lookback_hours=24,
        as_of=timestamp
    )

    # Test 5: Reject invalid machine identifiers.

    invalid_machine_test = get_machine_status(
        machine_id=999,
        timestamp=timestamp,
        as_of=timestamp
    )

    # Test 6: Reject unsupported sensor names.

    invalid_sensor_test = get_sensor_trends(
        machine_id=machine_id,
        timestamp=timestamp,
        sensor="temperature",
        as_of=timestamp
    )

    # Test 7: Reject excessive lookback requests.

    invalid_lookback_test = get_sensor_trends(
        machine_id=machine_id,
        timestamp=timestamp,
        lookback_hours=500,
        as_of=timestamp
    )

    # Test 8: Compare the latest trend readings
    # with the machine status readings.

    readings_consistent = False

    if (
        machine_status["status"] == "success"
        and all_sensor_trends["status"] == "success"
    ):

        readings_consistent = all(

            np.isclose(
                machine_status[
                    "current_sensor_readings"
                ][sensor],

                all_sensor_trends[
                    "sensor_statistics"
                ][sensor]["current_value"],

                rtol=0,
                atol=1e-4
            )

            for sensor in SENSORS
        )

    checks = {
        "Machine status retrieval": (
            machine_status["status"] == "success"
        ),

        "24-hour sensor trend analysis": (
            all_sensor_trends["status"] == "success"
            and all_sensor_trends.get(
                "available_observations"
            ) == 24
            and all_sensor_trends.get(
                "complete_window"
            ) is True
        ),

        "48-hour vibration analysis": (
            vibration_trends["status"] == "success"
            and vibration_trends.get(
                "available_observations"
            ) == 48
            and vibration_trends.get(
                "complete_window"
            ) is True
            and set(
                vibration_trends.get(
                    "sensor_statistics",
                    {}
                )
            ) == {"vibration"}
        ),

        "Future machine status guard": (
            future_status_test["status"] == "error"
            and "Future data" in
            future_status_test["message"]
        ),

        "Future sensor trend guard": (
            future_trend_test["status"] == "error"
            and "Future data" in
            future_trend_test["message"]
        ),

        "Invalid machine guard": (
            invalid_machine_test["status"] == "error"
            and "does not exist" in
            invalid_machine_test["message"]
        ),

        "Invalid sensor guard": (
            invalid_sensor_test["status"] == "error"
            and "Sensor must be" in
            invalid_sensor_test["message"]
        ),

        "Invalid lookback guard": (
            invalid_lookback_test["status"] == "error"
            and "lookback_hours must be" in
            invalid_lookback_test["message"]
        ),

        "Current reading consistency": (
            readings_consistent
        )
    }

    print("\n" + "=" * 70)

    print("SENSOR TOOL TEST SUMMARY")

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

        "checks": {
            name: bool(passed)
            for name, passed in checks.items()
        },

        "machine_status": machine_status,

        "all_sensor_trends": all_sensor_trends,

        "vibration_trends": vibration_trends,

        "future_status_test": future_status_test,

        "future_trend_test": future_trend_test,

        "invalid_machine_test": invalid_machine_test,

        "invalid_sensor_test": invalid_sensor_test,

        "invalid_lookback_test": invalid_lookback_test
    }

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        RESULT_DIR / "sensor_tools_test.json"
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
            "\nSENSOR TOOLS TEST "
            "COMPLETED SUCCESSFULLY"
        )

    else:

        print("\nSENSOR TOOLS TEST FAILED")

        raise SystemExit(1)


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="MaintAI sensor tools test"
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
