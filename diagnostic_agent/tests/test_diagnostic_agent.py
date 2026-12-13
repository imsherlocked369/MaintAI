
"""
MaintAI - Diagnostic Agent End-to-End Test

Tests autonomous diagnostic investigation using
Lehmus AI and the secure tool execution gateway.
"""

from pathlib import Path
import sys
import json


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from diagnostic_agent.agents.diagnostic_agent import DiagnosticAgent


MACHINE_ID = 25

SIMULATION_TIME = "2015-11-15 10:00:00"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "agent_evaluation"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "first_diagnostic_investigation.json"
)


# ============================================================
# 2. INVESTIGATION SCENARIO
# ============================================================

INVESTIGATION_REQUEST = """
Investigate the assigned machine for potential
component failure risks within the next 24 hours.

Assess data quality, determine the appropriate
prediction configuration, and investigate relevant
supporting evidence.

Examine historical sensor behaviour if additional
context is necessary.

Report potential risks, contradictory evidence,
limitations, and appropriate recommendations.

Do not invent measurement units, operating ranges,
failure mechanisms, or missing information.

Reference the evidence IDs supporting your findings.
"""


# ============================================================
# 3. CHECK INVESTIGATION RESULTS
# ============================================================

def evaluate_investigation(result):

    evidence = result.get("evidence", [])

    successful_evidence = [

        item for item in evidence

        if item.get("status") == "success"
    ]

    successful_tools = {

        item["tool"]

        for item in successful_evidence
    }

    validation_results = [

        item["result"]

        for item in successful_evidence

        if item["tool"] == "validate_sensor_data"
    ]

    prediction_results = [

        item["result"]

        for item in successful_evidence

        if item["tool"] == "predict_failure"
    ]

    metrics = result.get("metrics", {})

    report = result.get("diagnostic_report")

    checks = {

        "investigation_completed": (
            result.get("status") == "completed"
        ),

        "correct_machine": (
            result.get("machine_id") == MACHINE_ID
        ),

        "correct_simulation_time": (
            result.get("simulation_time")
            == SIMULATION_TIME
        ),

        "data_quality_assessed": (
            len(validation_results) > 0
        ),

        "prediction_performed": (
            len(prediction_results) > 0
        ),

        "multiple_tools_used": (
            len(successful_tools) >= 2
        ),

        "evidence_recorded": (
            len(successful_evidence) > 0
        ),

        "diagnostic_report_generated": (
            isinstance(report, str)
            and bool(report.strip())
        ),

        "tool_budget_respected": (
            0 <= metrics.get("tool_calls_used", -1)
            <= 20
        ),

        "iteration_budget_respected": (
            1 <= metrics.get("iterations", 0)
            <= 15
        )
    }

    # Verify prediction configuration.

    if validation_results and prediction_results:

        recommended = validation_results[-1].get(
            "recommended_configuration"
        )

        checks["recommended_configuration_used"] = (
            recommended is not None
            and all(
                prediction.get("configuration")
                == recommended

                for prediction in prediction_results
            )
        )

    else:

        checks["recommended_configuration_used"] = False

    passed = sum(checks.values())

    total = len(checks)

    return {

        "total_checks": total,

        "passed_checks": passed,

        "failed_checks": total - passed,

        "pass_rate_percent": round(
            100 * passed / total,
            2
        ),

        "checks": checks,

        "unique_successful_tools": sorted(
            successful_tools
        ),

        "report_grounding_verified": False
    }


# ============================================================
# 4. SAVE INVESTIGATION RESULTS
# ============================================================

def save_result(result, evaluation):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = {

        "scenario": "initial_full_data_investigation",

        "investigation": result,

        "evaluation": evaluation
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
            default=str
        )

    print("\nInvestigation saved to:")

    print(OUTPUT_FILE)


# ============================================================
# 5. DISPLAY EVALUATION
# ============================================================

def display_evaluation(result, evaluation):

    print("\n" + "=" * 65)

    print("FINAL DIAGNOSTIC REPORT")

    print("=" * 65)

    print(

        result.get("diagnostic_report")

        or "No diagnostic report generated."
    )

    print("\n" + "=" * 65)

    print("AUTONOMOUS INVESTIGATION TEST RESULTS")

    print("=" * 65)

    for name, passed in evaluation["checks"].items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print("\nTotal checks:", evaluation["total_checks"])

    print("Passed:", evaluation["passed_checks"])

    print("Failed:", evaluation["failed_checks"])

    print(
        "Pass rate:",
        evaluation["pass_rate_percent"],
        "%"
    )

    print("\nSuccessfully used tools:")

    for tool in evaluation["unique_successful_tools"]:

        print("-", tool)

    print("\nEXECUTION METRICS:")

    print(
        json.dumps(
            result.get("metrics", {}),
            indent=2
        )
    )

    print("\nREPORT VALIDATION:")

    print(
        "Numerical and factual grounding "
        "require separate validation."
    )


# ============================================================
# 6. MAIN TEST RUNNER
# ============================================================

def main():

    print("=" * 65)

    print("MaintAI - First Autonomous Investigation")

    print("=" * 65)

    agent = DiagnosticAgent(

        max_tool_calls=20,

        max_iterations=15,

        verbose=True
    )

    result = agent.investigate(

        machine_id=MACHINE_ID,

        simulation_time=SIMULATION_TIME,

        investigation_request=INVESTIGATION_REQUEST,

        source_availability={

            "telemetry": True,

            "errors": True,

            "maintenance": True,

            "metadata": True
        }
    )

    evaluation = evaluate_investigation(result)

    save_result(result, evaluation)

    display_evaluation(result, evaluation)

    if evaluation["failed_checks"] > 0:

        print("\nSOME INVESTIGATION CHECKS FAILED")

        sys.exit(1)

    else:

        print("\nALL BASIC INVESTIGATION CHECKS PASSED")


if __name__ == "__main__":

    main()
