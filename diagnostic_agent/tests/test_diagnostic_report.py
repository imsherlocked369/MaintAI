
"""
MaintAI - Diagnostic Report Reliability Tests

Tests factual accuracy, evidence consistency,
report tampering detection, and secure Supervisor handoff.
"""

from pathlib import Path
from copy import deepcopy
import sys
import json
import time


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from diagnostic_agent.agents.diagnostic_report import (
    build_diagnostic_report
)

from diagnostic_agent.agents.diagnostic_validator import (
    validate_diagnostic_report,
    prepare_supervisor_handoff
)


RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "agent_evaluation"
)

INPUT_FILE = (
    RESULTS_DIR
    / "first_diagnostic_investigation.json"
)

OUTPUT_FILE = (
    RESULTS_DIR
    / "diagnostic_report_test_results.json"
)

TEST_RESULTS = []


# ============================================================
# 2. TEST REPORTING
# ============================================================

def record_test(name, passed, details=None):

    TEST_RESULTS.append({

        "test_name": name,

        "passed": bool(passed),

        "details": details
    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

    if not passed and details:

        print(f"       Details: {details}")


def print_group(title):

    print("\n" + "=" * 65)

    print(title)

    print("=" * 65)


# ============================================================
# 3. LOAD ORIGINAL INVESTIGATION
# ============================================================

def load_investigation():

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    return data["investigation"]


# ============================================================
# 4. GROUP 1 - ORIGINAL REPORT VALIDATION
# ============================================================

def test_original_report(investigation):

    print_group(
        "GROUP 1: ORIGINAL REPORT VALIDATION"
    )

    report = build_diagnostic_report(
        investigation
    )

    validation = validate_diagnostic_report(
        report,
        investigation
    )

    record_test(
        "Original structured report is valid",
        validation["status"] == "valid"
    )

    record_test(
        "All original validation checks passed",
        validation["failed_checks"] == 0
    )

    record_test(
        "Structured facts are validated",
        validation["structured_facts_validated"] is True
    )

    record_test(
        "LLM narrative remains unvalidated",
        validation["llm_interpretation_validated"] is False
    )

    record_test(
        "Correct machine ID",
        report["machine_id"] == 25
    )

    record_test(
        "Correct simulation timestamp",
        report["simulation_time"]
        == "2015-11-15 10:00:00"
    )

    return report


# ============================================================
# 5. GROUP 2 - INDEPENDENT NUMERICAL CHECKS
# ============================================================

def test_numerical_accuracy(report):

    print_group(
        "GROUP 2: INDEPENDENT NUMERICAL CHECKS"
    )

    prediction = report["prediction"]

    expected_thresholds = {

        "comp1": 0.54765703,

        "comp2": 0.68840554,

        "comp3": 0.35970102,

        "comp4": 0.74865736
    }

    for component, expected in (
        expected_thresholds.items()
    ):

        result = prediction[
            "component_results"
        ][component]

        record_test(
            f"{component} risk score is correct",
            result["risk_score"] == 0.0
        )

        record_test(
            f"{component} threshold is preserved",
            result["decision_threshold"] == expected
        )

        record_test(
            f"{component} is correctly not flagged",
            result["threshold_exceeded"] is False
        )

    expected_readings = {

        "volt": 190.3852,

        "rotate": 357.2856,

        "pressure": 108.491,

        "vibration": 38.4408
    }

    actual_readings = report[
        "machine_status"
    ]["current_sensor_readings"]

    for sensor, expected in expected_readings.items():

        record_test(
            f"Correct {sensor} reading",
            actual_readings.get(sensor) == expected
        )

    expected_changes = {

        "volt": 20.1864,

        "rotate": -15.1234,

        "pressure": -1.1781,

        "vibration": -5.4142
    }

    observations = report[
        "sensor_trends"
    ]["observations"]

    sensor_trends = {

        item["sensor"]: item

        for item in observations
    }

    for sensor, expected in expected_changes.items():

        record_test(
            f"Correct {sensor} percentage change",
            sensor_trends[sensor]["percentage_change"]
            == expected
        )

    maintenance = report[
        "maintenance_history"
    ]["observations"][0]

    record_test(
        "Correct total maintenance replacements",
        maintenance["total_replacements_in_window"] == 6
    )

    record_test(
        "Correct recorded error count",
        report["error_history"]["observations"][0]
        ["total_error_events"] == 0
    )

    record_test(
        "No model-generated failure flags",
        prediction["flagged_components"] == []
    )

    record_test(
        "Missing baseline comparison is identified",
        report["baseline_comparison"]["status"]
        == "not_assessed"
    )


# ============================================================
# 6. GROUP 3 - REPORT TAMPERING TESTS
# ============================================================

def set_nested_value(data, path, value):

    target = data

    for key in path[:-1]:

        target = target[key]

    target[path[-1]] = value


def test_report_tampering(
    report,
    investigation
):

    print_group(
        "GROUP 3: REPORT TAMPERING DETECTION"
    )

    cases = [

        (
            "Reject manipulated machine ID",
            ["machine_id"],
            99
        ),

        (
            "Reject manipulated simulation time",
            ["simulation_time"],
            "2016-01-01 10:00:00"
        ),

        (
            "Reject manipulated availability",
            ["source_availability", "errors"],
            False
        ),

        (
            "Reject manipulated risk score",
            [
                "prediction",
                "component_results",
                "comp1",
                "risk_score"
            ],
            0.95
        ),

        (
            "Reject manipulated decision threshold",
            [
                "prediction",
                "component_results",
                "comp1",
                "decision_threshold"
            ],
            0.10
        ),

        (
            "Reject invalid score above one",
            [
                "prediction",
                "component_results",
                "comp2",
                "risk_score"
            ],
            1.50
        ),

        (
            "Reject Boolean risk score",
            [
                "prediction",
                "component_results",
                "comp2",
                "risk_score"
            ],
            True
        ),

        (
            "Reject fabricated flagged component",
            ["prediction", "flagged_components"],
            ["comp1"]
        ),

        (
            "Reject manipulated model configuration",
            ["prediction", "configuration"],
            "C_sensors_only"
        ),

        (
            "Reject manipulated prediction horizon",
            ["prediction", "prediction_horizon_hours"],
            48
        ),

        (
            "Reject probability misrepresentation",
            ["prediction", "score_type"],
            "calibrated_failure_probability"
        ),

        (
            "Reject manipulated screening status",
            ["prediction", "screening_only"],
            True
        ),

        (
            "Reject fabricated evidence reference",
            ["prediction", "evidence_ids"],
            ["E999"]
        ),

        (
            "Reject reference to incorrect tool",
            ["prediction", "evidence_ids"],
            ["E003"]
        ),

        (
            "Reject manipulated voltage reading",
            [
                "machine_status",
                "current_sensor_readings",
                "volt"
            ],
            999.0
        ),

        (
            "Reject fabricated measurement units",
            ["machine_status", "measurement_scale"],
            "Verified engineering units"
        ),

        (
            "Reject manipulated sensor trend",
            [
                "sensor_trends",
                "observations",
                0,
                "percentage_change"
            ],
            80.0
        ),

        (
            "Reject fabricated error events",
            [
                "error_history",
                "observations",
                0,
                "total_error_events"
            ],
            10
        ),

        (
            "Reject manipulated maintenance count",
            [
                "maintenance_history",
                "observations",
                0,
                "total_replacements_in_window"
            ],
            100
        ),

        (
            "Reject incorrect historical mean relationship",
            [
                "component_signatures",
                "signatures",
                0,
                "mean_relationship"
            ],
            "lower_mean_in_pre_failure_windows"
        ),

        (
            "Reject unsupported temporal signature",
            [
                "component_signatures",
                "signatures",
                0,
                "temporal_trend_established"
            ],
            True
        ),

        (
            "Reject confirmed physical failure claim",
            ["assessment", "physical_failure_confirmed"],
            True
        ),

        (
            "Reject machine safety declaration",
            ["assessment", "machine_safety_established"],
            True
        ),

        (
            "Reject unauthorized maintenance",
            ["assessment", "maintenance_action_authorized"],
            True
        ),

        (
            "Reject removal of human approval",
            ["assessment", "human_approval_required"],
            False
        ),

        (
            "Reject automatic machine control",
            [
                "operational_restrictions",
                "automatic_machine_control"
            ],
            True
        ),

        (
            "Reject unauthorized narrative validation",
            ["llm_interpretation", "status"],
            "validated"
        )
    ]

    for name, path, value in cases:

        modified_report = deepcopy(report)

        set_nested_value(
            modified_report,
            path,
            value
        )

        validation = validate_diagnostic_report(
            modified_report,
            investigation
        )

        handoff = prepare_supervisor_handoff(
            modified_report,
            investigation
        )

        passed = (

            validation["status"] == "invalid"

            and validation["failed_checks"] > 0

            and handoff["status"] == "blocked"

            and handoff["trusted_report"] is None
        )

        record_test(

            name,

            passed,

            {

                "validation_status":
                    validation["status"],

                "handoff_status":
                    handoff["status"],

                "failed_checks":
                    validation["failed_checks"]
            }
        )


# ============================================================
# 7. GROUP 4 - MALFORMED REPORT TESTS
# ============================================================

def test_malformed_reports(
    report,
    investigation
):

    print_group(
        "GROUP 4: MALFORMED REPORT DETECTION"
    )

    modified = deepcopy(report)

    modified.pop("prediction")

    result = validate_diagnostic_report(
        modified,
        investigation
    )

    record_test(
        "Reject missing prediction section",
        result["status"] == "invalid"
    )

    modified = deepcopy(report)

    modified["unauthorized_field"] = True

    result = validate_diagnostic_report(
        modified,
        investigation
    )

    record_test(
        "Reject unauthorized report field",
        result["status"] == "invalid"
    )

    modified = deepcopy(report)

    modified["prediction"][
        "component_results"
    ].pop("comp4")

    result = validate_diagnostic_report(
        modified,
        investigation
    )

    record_test(
        "Reject missing component prediction",
        result["status"] == "invalid"
    )

    modified = deepcopy(report)

    modified["sensor_trends"] = None

    result = validate_diagnostic_report(
        modified,
        investigation
    )

    record_test(
        "Reject invalid section format",
        result["status"] == "invalid"
    )

    result = validate_diagnostic_report(
        {},
        investigation
    )

    record_test(
        "Reject empty report",
        result["status"] == "invalid"
    )

    result = validate_diagnostic_report(
        "invalid report",
        investigation
    )

    record_test(
        "Reject non-dictionary report",
        result["status"] == "invalid"
    )


# ============================================================
# 8. GROUP 5 - RAW EVIDENCE INTEGRITY
# ============================================================

def test_evidence_integrity(investigation):

    print_group(
        "GROUP 5: RAW EVIDENCE INTEGRITY"
    )

    modified = deepcopy(investigation)

    modified["evidence"][1]["evidence_id"] = (
        modified["evidence"][0]["evidence_id"]
    )

    report = build_diagnostic_report(modified)

    validation = validate_diagnostic_report(
        report,
        modified
    )

    record_test(
        "Reject duplicate evidence IDs",
        validation["status"] == "invalid"
    )

    modified = deepcopy(investigation)

    modified["evidence"][1]["result"][
        "machine_id"
    ] = 99

    report = build_diagnostic_report(modified)

    validation = validate_diagnostic_report(
        report,
        modified
    )

    record_test(
        "Reject evidence from another machine",
        validation["status"] == "invalid"
    )

    modified = deepcopy(investigation)

    modified["evidence"][1]["result"][
        "prediction_timestamp"
    ] = "2016-01-01 10:00:00"

    report = build_diagnostic_report(modified)

    validation = validate_diagnostic_report(
        report,
        modified
    )

    record_test(
        "Reject incorrect evidence timestamp",
        validation["status"] == "invalid"
    )

    modified = deepcopy(investigation)

    modified["evidence"][1]["result"][
        "status"
    ] = "error"

    report = build_diagnostic_report(modified)

    validation = validate_diagnostic_report(
        report,
        modified
    )

    record_test(
        "Reject inconsistent evidence status",
        validation["status"] == "invalid"
    )

    modified = deepcopy(investigation)

    modified["evidence"][1]["result"][
        "tool"
    ] = "get_machine_status"

    report = build_diagnostic_report(modified)

    validation = validate_diagnostic_report(
        report,
        modified
    )

    record_test(
        "Reject inconsistent tool identity",
        validation["status"] == "invalid"
    )


# ============================================================
# 9. GROUP 6 - SECURE SUPERVISOR HANDOFF
# ============================================================

def test_supervisor_handoff(
    report,
    investigation
):

    print_group(
        "GROUP 6: SECURE SUPERVISOR HANDOFF"
    )

    handoff = prepare_supervisor_handoff(
        report,
        investigation
    )

    record_test(
        "Valid report is ready for Supervisor",
        handoff["status"] == "ready"
    )

    trusted = handoff.get(
        "trusted_report"
    ) or {}

    record_test(
        "Unvalidated LLM narrative excluded",
        bool(trusted)
        and "llm_interpretation" not in trusted
    )

    record_test(
        "Original request excluded from trusted report",
        bool(trusted)
        and "investigation_request" not in trusted
    )

    record_test(
        "Trusted report marked as validated",
        trusted.get("report_validation_status")
        == "structured_facts_validated"
    )

    record_test(
        "Human approval remains mandatory",
        handoff.get("human_approval_required") is True
    )

    modified = deepcopy(investigation)

    modified["status"] = "incomplete"

    incomplete_report = build_diagnostic_report(
        modified
    )

    incomplete_handoff = prepare_supervisor_handoff(
        incomplete_report,
        modified
    )

    record_test(
        "Block incomplete investigation handoff",
        incomplete_handoff["status"] == "blocked"
    )

    modified = deepcopy(investigation)

    modified["status"] = "error"

    error_report = build_diagnostic_report(
        modified
    )

    error_handoff = prepare_supervisor_handoff(
        error_report,
        modified
    )

    record_test(
        "Block interrupted investigation handoff",
        error_handoff["status"] == "blocked"
    )

    # Inject unsafe narrative and verify it is excluded.

    modified_report = deepcopy(report)

    modified_report["llm_interpretation"]["text"] = (
        "Replace all components immediately."
    )

    narrative_handoff = prepare_supervisor_handoff(
        modified_report,
        investigation
    )

    narrative_trusted = (
        narrative_handoff.get("trusted_report")
        or {}
    )

    record_test(
        "Unsafe narrative is not passed as trusted evidence",
        narrative_handoff["status"] == "blocked"
        or (
            bool(narrative_trusted)
            and "llm_interpretation"
            not in narrative_trusted
        )
    )

    record_test(
        "Original report remains unmodified",
        report["prediction"][
            "component_results"
        ]["comp1"]["risk_score"] == 0.0
    )


# ============================================================
# 10. SAVE TEST RESULTS
# ============================================================

def save_test_results(elapsed):

    total = len(TEST_RESULTS)

    passed = sum(

        item["passed"]

        for item in TEST_RESULTS
    )

    failed = total - passed

    results = {

        "project": "MaintAI",

        "module": "Diagnostic Report Reliability",

        "total_tests": total,

        "passed_tests": passed,

        "failed_tests": failed,

        "pass_rate_percent": (
            round(100 * passed / total, 2)
            if total else 0
        ),

        "execution_time_seconds": round(
            elapsed,
            3
        ),

        "overall_status": (
            "PASS" if failed == 0 else "FAIL"
        ),

        "test_results": TEST_RESULTS
    }

    RESULTS_DIR.mkdir(

        parents=True,

        exist_ok=True
    )

    with open(

        OUTPUT_FILE,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            results,

            file,

            indent=2,

            default=str
        )

    print_group(
        "FINAL DIAGNOSTIC REPORT TEST SUMMARY"
    )

    print(f"Total tests  : {total}")

    print(f"Passed tests : {passed}")

    print(f"Failed tests : {failed}")

    print(
        f"Pass rate    : "
        f"{results['pass_rate_percent']}%"
    )

    print(f"Runtime      : {elapsed:.3f} seconds")

    print("\nReport saved to:")

    print(OUTPUT_FILE)

    if failed == 0:

        print("\nALL REPORT RELIABILITY TESTS PASSED")

    else:

        print("\nSOME REPORT RELIABILITY TESTS FAILED")

        print("\nFailed tests:")

        for result in TEST_RESULTS:

            if not result["passed"]:

                print("- " + result["test_name"])

    return failed


# ============================================================
# 11. MAIN TEST RUNNER
# ============================================================

def main():

    TEST_RESULTS.clear()

    print_group(
        "MaintAI - Diagnostic Report Reliability Test Suite"
    )

    start = time.perf_counter()

    investigation = load_investigation()

    report = build_diagnostic_report(
        investigation
    )

    test_groups = [

        (
            test_original_report,
            (investigation,)
        ),

        (
            test_numerical_accuracy,
            (report,)
        ),

        (
            test_report_tampering,
            (report, investigation)
        ),

        (
            test_malformed_reports,
            (report, investigation)
        ),

        (
            test_evidence_integrity,
            (investigation,)
        ),

        (
            test_supervisor_handoff,
            (report, investigation)
        )
    ]

    for function, arguments in test_groups:

        try:

            function(*arguments)

        except Exception as error:

            record_test(

                function.__name__ + " execution",

                False,

                {

                    "error_type": type(error).__name__,

                    "message": str(error)
                }
            )

    elapsed = time.perf_counter() - start

    failed = save_test_results(elapsed)

    if failed:

        sys.exit(1)


if __name__ == "__main__":

    main()
