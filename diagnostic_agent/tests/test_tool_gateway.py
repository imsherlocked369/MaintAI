
from pathlib import Path
import sys
import json
import time

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from diagnostic_agent.tools.tool_gateway import ToolGateway


MACHINE_ID = 25
SIMULATION_TIME = "2015-11-15 10:00:00"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "diagnostic_tools"
)

OUTPUT_FILE = OUTPUT_DIR / "tool_gateway_test.json"

TEST_RESULTS = []


# ============================================================
# TEST REPORTING FUNCTIONS
# ============================================================

def record_test(name, passed, details=None):

    result = {
        "test_name": name,
        "passed": bool(passed),
        "details": details
    }

    TEST_RESULTS.append(result)

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

    if not passed and details:
        print(f"       Details: {details}")


def check_status(name, result, expected_status):

    passed = (
        isinstance(result, dict)
        and result.get("status") == expected_status
    )

    record_test(
        name,
        passed,
        {
            "expected_status": expected_status,
            "actual_status": (
                result.get("status")
                if isinstance(result, dict)
                else None
            ),
            "error": (
                result.get("error")
                if isinstance(result, dict)
                else None
            )
        }
    )


def check_exception(name, function):

    try:

        function()

        record_test(
            name,
            False,
            "Expected ValueError was not raised."
        )

    except ValueError as error:

        record_test(
            name,
            True,
            str(error)
        )

    except Exception as error:

        record_test(
            name,
            False,
            f"Unexpected exception: {type(error).__name__}"
        )


# ============================================================
# TEST GROUP 1: NORMAL TOOL EXECUTION
# ============================================================

def test_normal_execution():

    print("\n" + "=" * 60)
    print("GROUP 1: NORMAL TOOL EXECUTION")
    print("=" * 60)

    gateway = ToolGateway(
        machine_id=MACHINE_ID,
        simulation_time=SIMULATION_TIME
    )

    cases = [

        (
            "Data quality validation",
            "validate_sensor_data",
            {}
        ),

        (
            "Full model failure prediction",
            "predict_failure",
            {"configuration": "A_full"}
        ),

        (
            "Machine status retrieval",
            "get_machine_status",
            {}
        ),

        (
            "Sensor trend analysis",
            "get_sensor_trends",
            {
                "lookback_hours": 48,
                "sensor": "vibration"
            }
        ),

        (
            "Error history retrieval",
            "get_error_history",
            {
                "lookback_hours": 48,
                "error_type": "all"
            }
        ),

        (
            "Maintenance history retrieval",
            "get_maintenance_history",
            {
                "lookback_days": 90,
                "component": "all"
            }
        ),

        (
            "Machine baseline comparison",
            "compare_machine_baseline",
            {
                "baseline_days": 30,
                "recent_hours": 24,
                "sensor": "all"
            }
        ),

        (
            "Component signature retrieval",
            "get_component_signature",
            {"component": "comp1"}
        )
    ]

    for name, tool, arguments in cases:

        result = gateway.execute(
            tool,
            arguments
        )

        check_status(
            name,
            result,
            "success"
        )

    return gateway


# ============================================================
# TEST GROUP 2: SECURITY RESTRICTIONS
# ============================================================

def test_security_restrictions():

    print("\n" + "=" * 60)
    print("GROUP 2: SECURITY RESTRICTIONS")
    print("=" * 60)

    gateway = ToolGateway(
        machine_id=MACHINE_ID,
        simulation_time=SIMULATION_TIME
    )

    cases = [

        (
            "Reject unauthorized tool",
            "delete_machine_data",
            {}
        ),

        (
            "Reject machine ID override",
            "get_machine_status",
            {"machine_id": 99}
        ),

        (
            "Reject future timestamp override",
            "get_machine_status",
            {"timestamp": "2016-01-01 10:00:00"}
        ),

        (
            "Reject simulation clock override",
            "get_machine_status",
            {"as_of": "2016-01-01 10:00:00"}
        ),

        (
            "Reject availability override",
            "validate_sensor_data",
            {
                "source_availability": {
                    "errors": True
                }
            }
        ),

        (
            "Reject invalid sensor",
            "get_sensor_trends",
            {"sensor": "temperature"}
        ),

        (
            "Reject excessive lookback",
            "get_sensor_trends",
            {"lookback_hours": 99999}
        ),

        (
            "Reject negative lookback",
            "get_sensor_trends",
            {"lookback_hours": -24}
        ),

        (
            "Reject incorrect argument type",
            "get_sensor_trends",
            {"lookback_hours": "48"}
        ),

        (
            "Reject Boolean as integer",
            "get_sensor_trends",
            {"lookback_hours": True}
        ),

        (
            "Reject invalid component",
            "get_component_signature",
            {"component": "comp99"}
        ),

        (
            "Reject invalid error category",
            "get_error_history",
            {"error_type": "error99"}
        ),

        (
            "Reject invalid prediction model",
            "predict_failure",
            {"configuration": "unknown_model"}
        ),

        (
            "Reject non-dictionary arguments",
            "get_machine_status",
            ["invalid"]
        )
    ]

    for name, tool, arguments in cases:

        result = gateway.execute(
            tool,
            arguments
        )

        check_status(
            name,
            result,
            "error"
        )


# ============================================================
# TEST GROUP 3: TEMPORAL AND CONTEXT RESTRICTIONS
# ============================================================

def test_context_restrictions():

    print("\n" + "=" * 60)
    print("GROUP 3: TEMPORAL AND CONTEXT RESTRICTIONS")
    print("=" * 60)

    check_exception(
        "Reject training-period replay",
        lambda: ToolGateway(
            machine_id=MACHINE_ID,
            simulation_time="2015-06-01 10:00:00"
        )
    )

    check_exception(
        "Reject validation-period replay",
        lambda: ToolGateway(
            machine_id=MACHINE_ID,
            simulation_time="2015-09-01 10:00:00"
        )
    )

    check_exception(
        "Reject time beyond dataset",
        lambda: ToolGateway(
            machine_id=MACHINE_ID,
            simulation_time="2017-01-01 10:00:00"
        )
    )

    check_exception(
        "Reject non-integer machine ID",
        lambda: ToolGateway(
            machine_id="25",
            simulation_time=SIMULATION_TIME
        )
    )

    check_exception(
        "Reject negative machine ID",
        lambda: ToolGateway(
            machine_id=-1,
            simulation_time=SIMULATION_TIME
        )
    )

    check_exception(
        "Reject non-hourly timestamp",
        lambda: ToolGateway(
            machine_id=MACHINE_ID,
            simulation_time="2015-11-15 10:30:00"
        )
    )

    check_exception(
        "Reject unknown data source",
        lambda: ToolGateway(
            machine_id=MACHINE_ID,
            simulation_time=SIMULATION_TIME,
            source_availability={
                "unknown_source": False
            }
        )
    )

    check_exception(
        "Reject invalid availability type",
        lambda: ToolGateway(
            machine_id=MACHINE_ID,
            simulation_time=SIMULATION_TIME,
            source_availability={
                "errors": "False"
            }
        )
    )

    check_exception(
        "Reject zero tool call limit",
        lambda: ToolGateway(
            machine_id=MACHINE_ID,
            simulation_time=SIMULATION_TIME,
            max_tool_calls=0
        )
    )


# ============================================================
# TEST GROUP 4: DEGRADED DATA SCENARIOS
# ============================================================

def test_data_availability():

    print("\n" + "=" * 60)
    print("GROUP 4: DEGRADED DATA SCENARIOS")
    print("=" * 60)

    # --------------------------------------------------------
    # Scenario A: Error data unavailable
    # --------------------------------------------------------

    print("\nScenario A: Error data unavailable")

    gateway = ToolGateway(
        machine_id=MACHINE_ID,
        simulation_time=SIMULATION_TIME,
        source_availability={
            "errors": False
        }
    )

    result = gateway.execute(
        "validate_sensor_data"
    )

    check_status(
        "Validate missing-error scenario",
        result,
        "success"
    )

    record_test(
        "Recommend B_no_errors configuration",
        result.get("recommended_configuration")
        == "B_no_errors",
        result.get("recommended_configuration")
    )

    check_status(
        "Block unavailable error history",
        gateway.execute("get_error_history"),
        "error"
    )

    check_status(
        "Block full model without errors",
        gateway.execute(
            "predict_failure",
            {"configuration": "A_full"}
        ),
        "error"
    )

    check_status(
        "Allow no-errors model",
        gateway.execute(
            "predict_failure",
            {"configuration": "B_no_errors"}
        ),
        "success"
    )

    # --------------------------------------------------------
    # Scenario B: Maintenance data unavailable
    # --------------------------------------------------------

    print("\nScenario B: Maintenance data unavailable")

    gateway = ToolGateway(
        machine_id=MACHINE_ID,
        simulation_time=SIMULATION_TIME,
        source_availability={
            "maintenance": False
        }
    )

    check_status(
        "Block unavailable maintenance history",
        gateway.execute("get_maintenance_history"),
        "error"
    )

    check_status(
        "Block full model without maintenance",
        gateway.execute(
            "predict_failure",
            {"configuration": "A_full"}
        ),
        "error"
    )

    check_status(
        "Block no-errors model without maintenance",
        gateway.execute(
            "predict_failure",
            {"configuration": "B_no_errors"}
        ),
        "error"
    )

    result = gateway.execute(
        "predict_failure",
        {"configuration": "C_sensors_only"}
    )

    check_status(
        "Allow sensors-only screening model",
        result,
        "success"
    )

    record_test(
        "Identify sensors-only model as screening",
        result.get("screening_only") is True
    )

    # --------------------------------------------------------
    # Scenario C: Only telemetry available
    # --------------------------------------------------------

    print("\nScenario C: Only telemetry available")

    gateway = ToolGateway(
        machine_id=MACHINE_ID,
        simulation_time=SIMULATION_TIME,
        source_availability={
            "errors": False,
            "maintenance": False,
            "metadata": False
        }
    )

    result = gateway.execute(
        "validate_sensor_data"
    )

    check_status(
        "Validate sensors-only scenario",
        result,
        "success"
    )

    record_test(
        "Recommend C_sensors_only configuration",
        result.get("recommended_configuration")
        == "C_sensors_only",
        result.get("recommended_configuration")
    )

    check_status(
        "Allow sensors-only prediction",
        gateway.execute(
            "predict_failure",
            {"configuration": "C_sensors_only"}
        ),
        "success"
    )

    check_status(
        "Allow telemetry baseline comparison",
        gateway.execute(
            "compare_machine_baseline"
        ),
        "success"
    )

    check_status(
        "Block metadata-dependent machine status",
        gateway.execute(
            "get_machine_status"
        ),
        "error"
    )

    check_status(
        "Block metadata-dependent trend tool",
        gateway.execute(
            "get_sensor_trends"
        ),
        "error"
    )

    check_status(
        "Allow static component knowledge",
        gateway.execute(
            "get_component_signature"
        ),
        "success"
    )

    # --------------------------------------------------------
    # Scenario D: Telemetry unavailable
    # --------------------------------------------------------

    print("\nScenario D: Telemetry unavailable")

    gateway = ToolGateway(
        machine_id=MACHINE_ID,
        simulation_time=SIMULATION_TIME,
        source_availability={
            "telemetry": False
        }
    )

    result = gateway.execute(
        "validate_sensor_data"
    )

    check_status(
        "Validate missing-telemetry scenario",
        result,
        "success"
    )

    record_test(
        "Block prediction without telemetry",
        result.get("prediction_allowed") is False
    )

    for configuration in [
        "A_full",
        "B_no_errors",
        "C_sensors_only"
    ]:

        check_status(
            f"Block {configuration} without telemetry",
            gateway.execute(
                "predict_failure",
                {"configuration": configuration}
            ),
            "error"
        )

    check_status(
        "Block sensor trends without telemetry",
        gateway.execute("get_sensor_trends"),
        "error"
    )

    check_status(
        "Allow available error history",
        gateway.execute("get_error_history"),
        "success"
    )


# ============================================================
# TEST GROUP 5: CALL LIMIT AND EXECUTION HISTORY
# ============================================================

def test_execution_controls():

    print("\n" + "=" * 60)
    print("GROUP 5: EXECUTION CONTROLS")
    print("=" * 60)

    gateway = ToolGateway(
        machine_id=MACHINE_ID,
        simulation_time=SIMULATION_TIME,
        max_tool_calls=3
    )

    for number in range(1, 4):

        result = gateway.execute(
            "get_component_signature",
            {"component": "comp1"}
        )

        check_status(
            f"Allow tool call {number}",
            result,
            "success"
        )

    result = gateway.execute(
        "get_component_signature"
    )

    check_status(
        "Block fourth call after limit",
        result,
        "error"
    )

    context = gateway.get_context()

    record_test(
        "Correct tool call count",
        context.get("tool_calls_used") == 3
    )

    record_test(
        "No remaining tool calls",
        context.get("remaining_tool_calls") == 0
    )

    history = gateway.get_execution_history()

    record_test(
        "Execution history records three counted calls",
        len(history) == 3
    )

    record_test(
        "Execution history includes assigned machine",
        all(
            item.get("machine_id") == MACHINE_ID
            for item in history
        )
    )

    record_test(
        "Execution history includes simulation time",
        all(
            item.get("simulation_time")
            == SIMULATION_TIME
            for item in history
        )
    )

    record_test(
        "Execution history includes timing",
        all(
            "gateway_execution_time_ms" in item
            for item in history
        )
    )

    # Verify that returned logs cannot alter internal history.

    if history:

        history[0]["machine_id"] = 999

    fresh_history = gateway.get_execution_history()

    record_test(
        "Protect internal execution history",
        bool(fresh_history)
        and fresh_history[0]["machine_id"] == MACHINE_ID
    )

    # Verify that returned context cannot change availability.

    context["source_availability"]["errors"] = False

    record_test(
        "Protect trusted source availability",
        gateway.get_context()
        ["source_availability"]["errors"] is True
    )


# ============================================================
# TEST GROUP 6: TRUSTED CONTEXT INTEGRITY
# ============================================================

def test_context_integrity():

    print("\n" + "=" * 60)
    print("GROUP 6: TRUSTED CONTEXT INTEGRITY")
    print("=" * 60)

    gateway = ToolGateway(
        machine_id=MACHINE_ID,
        simulation_time=SIMULATION_TIME
    )

    gateway.execute(
        "get_machine_status",
        {"machine_id": 99}
    )

    gateway.execute(
        "get_machine_status",
        {"timestamp": "2017-01-01 00:00:00"}
    )

    result = gateway.execute(
        "get_machine_status"
    )

    record_test(
        "Assigned machine remains unchanged",
        result.get("machine_id") == MACHINE_ID
    )

    record_test(
        "Simulation timestamp remains unchanged",
        result.get("timestamp") == SIMULATION_TIME
    )

    history = gateway.get_execution_history()

    record_test(
        "Rejected requests are recorded",
        len(history) == 3
        and history[0].get("status") == "error"
        and history[1].get("status") == "error"
    )

    record_test(
        "Valid execution works after rejected requests",
        result.get("status") == "success"
    )

    readings = result.get(
        "current_sensor_readings",
        {}
    )

    expected_readings = {
        "volt": 190.3852,
        "rotate": 357.2856,
        "pressure": 108.491,
        "vibration": 38.4408
    }

    for sensor, expected in expected_readings.items():

        actual = readings.get(sensor)

        record_test(
            f"Verify actual {sensor} reading",
            isinstance(actual, (int, float))
            and abs(actual - expected) < 0.001,
            {
                "expected": expected,
                "actual": actual
            }
        )


# ============================================================
# SAVE TEST REPORT
# ============================================================

def save_report(elapsed):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    total = len(TEST_RESULTS)

    passed = sum(
        item["passed"]
        for item in TEST_RESULTS
    )

    failed = total - passed

    report = {

        "project": "MaintAI",

        "module": "Secure Tool Execution Gateway",

        "machine_id": MACHINE_ID,

        "simulation_time": SIMULATION_TIME,

        "total_tests": total,

        "passed_tests": passed,

        "failed_tests": failed,

        "pass_rate_percent": round(
            100 * passed / total,
            2
        ) if total else 0,

        "execution_time_seconds": round(
            elapsed,
            2
        ),

        "overall_status": (
            "PASS" if failed == 0 else "FAIL"
        ),

        "test_results": TEST_RESULTS
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            default=str
        )

    print("\n" + "=" * 60)
    print("FINAL GATEWAY TEST SUMMARY")
    print("=" * 60)

    print(f"Total tests  : {total}")
    print(f"Passed tests : {passed}")
    print(f"Failed tests : {failed}")
    print(
        f"Pass rate    : "
        f"{report['pass_rate_percent']:.2f}%"
    )
    print(f"Runtime      : {elapsed:.2f} seconds")

    print(f"\nReport saved to:\n{OUTPUT_FILE}")

    if failed == 0:

        print("\nALL GATEWAY TESTS PASSED")

    else:

        print("\nSOME GATEWAY TESTS FAILED")

        print("\nFailed test cases:")

        for result in TEST_RESULTS:

            if not result["passed"]:

                print(
                    "- " + result["test_name"]
                )

    return failed


# ============================================================
# MAIN TEST RUNNER
# ============================================================

def main():

    TEST_RESULTS.clear()

    print("=" * 60)
    print("MaintAI - Secure Tool Gateway Test Suite")
    print("=" * 60)

    print(f"Machine ID      : {MACHINE_ID}")
    print(f"Simulation time : {SIMULATION_TIME}")

    start = time.perf_counter()

    test_groups = [

        test_normal_execution,

        test_security_restrictions,

        test_context_restrictions,

        test_data_availability,

        test_execution_controls,

        test_context_integrity
    ]

    for test_group in test_groups:

        try:

            test_group()

        except Exception as error:

            record_test(
                f"{test_group.__name__} execution",
                False,
                {
                    "error_type": type(error).__name__,
                    "message": str(error)
                }
            )

    elapsed = time.perf_counter() - start

    failed = save_report(elapsed)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
