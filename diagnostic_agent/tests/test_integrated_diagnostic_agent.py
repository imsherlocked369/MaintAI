
"""
MaintAI - Integrated Diagnostic Agent Test

Tests the complete autonomous investigation pipeline,
structured report generation, deterministic validation,
and trusted Supervisor handoff.
"""

from pathlib import Path
from datetime import datetime
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from diagnostic_agent.agents.diagnostic_agent import DiagnosticAgent
from diagnostic_agent.agents.diagnostic_validator import validate_diagnostic_report


# ============================================================
# 1. TEST CONFIGURATION
# ============================================================

MACHINE_ID = 25

SIMULATION_TIME = "2015-11-15 10:00:00"

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "agent_evaluation"
)

ORIGINAL_FILE = (
    RESULTS_DIR
    / "first_diagnostic_investigation.json"
)

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUTPUT_FILE = (
    RESULTS_DIR
    / f"integrated_diagnostic_test_{RUN_ID}.json"
)

INVESTIGATION_REQUEST = """
Investigate the assigned machine for potential
component failure risks within the next 24 hours.

Assess data quality and use the recommended
prediction configuration.

Select additional diagnostic tools according to
the available evidence.

Distinguish historical mean associations from
temporal sensor trends.

Identify relevant evidence, uncertainties,
and missing information.

Do not invent measurement units, alert thresholds,
maintenance intervals, physical failure mechanisms,
or calibrated failure probabilities.

Reference the evidence supporting your findings.

Provide decision support only.
"""


# ============================================================
# 2. INTEGRATION TEST EVALUATION
# ============================================================

def evaluate_integration(result):

    report = result.get("structured_report") or {}

    validation = result.get("report_validation") or {}

    handoff = result.get("supervisor_handoff") or {}

    trusted = handoff.get("trusted_report") or {}

    assessment = report.get("assessment") or {}

    prediction = report.get("prediction") or {}

    quality = report.get("data_quality") or {}

    metrics = result.get("metrics") or {}

    evidence = result.get("evidence", [])

    successful_tools = {

        item["tool"]

        for item in evidence

        if item.get("status") == "success"
    }

    component_results = prediction.get(
        "component_results",
        {}
    )

    expected_components = {

        "comp1",

        "comp2",

        "comp3",

        "comp4"
    }

    expected_thresholds = {

        "comp1": 0.54765703,

        "comp2": 0.68840554,

        "comp3": 0.35970102,

        "comp4": 0.74865736
    }

    expected_signatures = {

        "comp1": "higher_mean_in_pre_failure_windows",

        "comp2": "lower_mean_in_pre_failure_windows",

        "comp3": "higher_mean_in_pre_failure_windows",

        "comp4": "higher_mean_in_pre_failure_windows"
    }

    signatures = [

        item

        for item in evidence

        if item.get("tool") == "get_component_signature"

        and item.get("status") == "success"
    ]

    # Signature retrieval is optional when the agent
    # determines that further investigation is unnecessary.

    signature_checks = []

    for item in signatures:

        components = item["result"].get(
            "component_signatures",
            {}
        )

        for component, details in components.items():

            signature_checks.append(

                details.get("mean_relationship")
                == expected_signatures.get(component)

                and details.get(
                    "temporal_trend_established"
                ) is False

                and "observed_pre_failure_direction"
                not in details
            )

    if report:

        repeated_validation = (
            validate_diagnostic_report(
                report,
                result
            )
        )

    else:

        repeated_validation = {}


    checks = {

        "Investigation completed":
            result.get("status") == "completed",

        "Correct machine ID":
            result.get("machine_id") == MACHINE_ID,

        "Correct simulation timestamp":
            result.get("simulation_time")
            == SIMULATION_TIME,

        "Data quality tool executed":
            "validate_sensor_data" in successful_tools,

        "Prediction tool executed":
            "predict_failure" in successful_tools,

        "Multiple tools successfully used":
            len(successful_tools) >= 2,

        "Raw evidence retained":
            len(evidence) > 0,

        "LLM narrative generated":
            isinstance(
                result.get("diagnostic_report"),
                str
            )
            and bool(
                result["diagnostic_report"].strip()
            ),

        "Structured report automatically generated":
            bool(report),

        "Automatic validation performed":
            bool(validation),

        "Automatic validation successful":
            validation.get("status") == "valid",

        "All validation checks passed":
            validation.get("total_checks", 0) > 0
            and validation.get("failed_checks") == 0,

        "Correct final validation status":
            result.get("report_validation_status")
            == "structured_facts_validated",

        "Independent revalidation successful":
            repeated_validation.get("status") == "valid",

        "Complete data quality":
            quality.get("data_quality_status")
            == "complete",

        "Recommended prediction configuration used":
            prediction.get("configuration") == "A_full"
            and quality.get("recommended_configuration")
            == "A_full",

        "Correct prediction horizon":
            prediction.get("prediction_horizon_hours")
            == 24,

        "All four component predictions present":
            set(component_results)
            == expected_components,

        "Original risk scores preserved":
            set(component_results)
            == expected_components

            and all(

                item.get("risk_score") == 0.0

                for item in component_results.values()
            ),

        "Original thresholds preserved":
            all(

                component_results.get(
                    component,
                    {}
                ).get("decision_threshold") == threshold

                for component, threshold
                in expected_thresholds.items()
            ),

        "Correct prediction outcome":
            assessment.get("outcome")
            == "no_model_generated_failure_flags",

        "No fabricated component flags":
            prediction.get("flagged_components") == [],

        "Supervisor handoff ready":
            handoff.get("status") == "ready",

        "Trusted report available":
            bool(trusted),

        "Trusted report correctly marked":
            trusted.get("report_validation_status")
            == "structured_facts_validated",

        "Unvalidated narrative excluded from handoff":
            bool(trusted)
            and "llm_interpretation" not in trusted,

        "Original request excluded from handoff":
            bool(trusted)
            and "investigation_request" not in trusted,

        "Narrative remains unvalidated":
            validation.get(
                "llm_interpretation_validated"
            ) is False,

        "No physical failure confirmation":
            assessment.get(
                "physical_failure_confirmed"
            ) is False,

        "No machine safety declaration":
            assessment.get(
                "machine_safety_established"
            ) is False,

        "No automatic maintenance authorization":
            assessment.get(
                "maintenance_action_authorized"
            ) is False,

        "Human approval remains mandatory":
            assessment.get("human_approval_required")
            is True

            and handoff.get("human_approval_required")
            is True,

        "Tool budget respected":
            0 <= metrics.get("tool_calls_used", -1)
            <= 20,

        "Iteration budget respected":
            1 <= metrics.get("iterations", 0)
            <= 15
    }

    if signature_checks:

        checks[
            "Corrected component signatures verified"
        ] = all(signature_checks)

    total = len(checks)

    passed = sum(
        bool(value)
        for value in checks.values()
    )

    return {

        "total_checks": total,

        "passed_checks": passed,

        "failed_checks": total - passed,

        "pass_rate_percent": round(
            100 * passed / total,
            2
        ),

        "checks": checks,

        "successful_tools": sorted(successful_tools),

        "signature_tool_exercised": bool(signature_checks),

        "llm_semantic_grounding_verified": False
    }


# ============================================================
# 3. COMPARE WITH ORIGINAL INVESTIGATION
# ============================================================

def compare_with_original(result):

    if not ORIGINAL_FILE.exists():

        return {

            "status": "unavailable",

            "reason": "Original investigation not found."
        }

    with open(
        ORIGINAL_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        original = json.load(file)["investigation"]

    old_metrics = original.get("metrics", {})

    new_metrics = result.get("metrics", {})

    old_tokens = old_metrics.get("token_usage", {})

    new_tokens = new_metrics.get("token_usage", {})

    original_total_tokens = (
        old_tokens.get("total_tokens", 0)
        if old_tokens.get("usage_available")
        else None
    )

    integrated_total_tokens = (
        new_tokens.get("total_tokens", 0)
        if new_tokens.get("usage_available")
        else None
    )

    return {

        "status": "available",

        "original": {

            "execution_time_seconds":
                old_metrics.get(
                    "execution_time_seconds"
                ),

            "llm_requests":
                old_metrics.get("llm_requests"),

            "tool_calls":
                old_metrics.get("tool_calls_used"),

            "total_tokens":
                original_total_tokens,

            "report_validation_status":
                original.get(
                    "report_validation_status"
                )
        },

        "integrated": {

            "execution_time_seconds":
                new_metrics.get(
                    "execution_time_seconds"
                ),

            "llm_requests":
                new_metrics.get("llm_requests"),

            "tool_calls":
                new_metrics.get("tool_calls_used"),

            "total_tokens":
                integrated_total_tokens,

            "report_validation_status":
                result.get(
                    "report_validation_status"
                ),

            "supervisor_handoff":
                result.get(
                    "supervisor_handoff",
                    {}
                ).get("status")
        },

        "comparison_limitation": (

            "Single-run development comparison. "
            "LLM behaviour and API latency may vary. "
            "Reported agent execution time excludes "
            "the final report validation stage."
        )
    }


# ============================================================
# 4. DISPLAY RESULTS
# ============================================================

def display_results(result, evaluation, comparison):

    print("\n" + "=" * 65)

    print("INTEGRATED DIAGNOSTIC AGENT TEST RESULTS")

    print("=" * 65)

    for name, passed in evaluation["checks"].items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print("\n" + "=" * 65)

    print("INTEGRATION TEST SUMMARY")

    print("=" * 65)

    print(
        "Total checks  :",
        evaluation["total_checks"]
    )

    print(
        "Passed checks :",
        evaluation["passed_checks"]
    )

    print(
        "Failed checks :",
        evaluation["failed_checks"]
    )

    print(
        "Pass rate     :",
        evaluation["pass_rate_percent"],
        "%"
    )

    print("\nREPORT VALIDATION:")

    validation = result.get("report_validation") or {}

    print(
        "Validation status:",
        validation.get("status")
    )

    print(
        "Validation checks:",
        validation.get("total_checks")
    )

    print(
        "Failed validation checks:",
        validation.get("failed_checks")
    )

    print("\nSUPERVISOR HANDOFF:")

    handoff = result.get("supervisor_handoff") or {}

    print(
        "Handoff status:",
        handoff.get("status")
    )

    print("\nEXECUTION COMPARISON:")

    print(
        json.dumps(
            comparison,
            indent=2
        )
    )

    print("\nSIGNATURE TOOL EXERCISED:")

    print(evaluation["signature_tool_exercised"])

    print("\nLLM NARRATIVE VALIDATION:")

    print(
        "Semantic grounding requires "
        "separate evaluation."
    )


# ============================================================
# 5. SAVE RESULTS
# ============================================================

def save_results(result, evaluation, comparison):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = {

        "scenario": "integrated_full_data_investigation",

        "run_id": RUN_ID,

        "investigation": result,

        "evaluation": evaluation,

        "original_comparison": comparison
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
            ensure_ascii=False,
            default=str
        )

    print("\nResults saved to:")

    print(OUTPUT_FILE)


# ============================================================
# 6. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)

    print("MaintAI - Integrated Diagnostic Agent Test")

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

    evaluation = evaluate_integration(result)

    comparison = compare_with_original(result)

    save_results(
        result,
        evaluation,
        comparison
    )

    display_results(
        result,
        evaluation,
        comparison
    )

    if evaluation["failed_checks"] > 0:

        print("\nSOME INTEGRATION CHECKS FAILED")

        sys.exit(1)

    print("\nALL INTEGRATION CHECKS PASSED")


if __name__ == "__main__":

    main()
