
"""
MaintAI - Evidence Compressor Reliability Test

Verifies preservation of critical diagnostic information
and confirms that compression does not modify raw evidence.
"""

from pathlib import Path
from copy import deepcopy
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from diagnostic_agent.agents.evidence_compressor import (
    compress_tool_result,
    build_compact_evidence_payload,
    measure_investigation_compression,
    compact_json
)


INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "agent_evaluation"
    / "scenario_runs"
    / "20261202_163124_337537"
    / "DEV02_repeat_01.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "agent_evaluation"
    / "evidence_compressor_test.json"
)


# Critical fields that must remain unchanged.

REQUIRED_FIELDS = {

    "validate_sensor_data": [
        "data_quality_status",
        "prediction_allowed",
        "recommended_configuration",
        "eligible_configurations",
        "screening_only",
        "source_checks"
    ],

    "predict_failure": [
        "configuration",
        "prediction_horizon_hours",
        "component_results",
        "flagged_components",
        "score_type",
        "screening_only",
        "investigation_recommended"
    ],

    "get_component_signature": [
        "component_filter",
        "component_signatures"
    ],

    "get_sensor_trends": [
        "lookback_hours",
        "sensor_statistics",
        "data_coverage_percentage",
        "complete_window"
    ],

    "get_error_history": [
        "lookback_hours",
        "error_counts",
        "error_details",
        "total_error_events",
        "recent_events",
        "events_truncated"
    ],

    "get_maintenance_history": [
        "component_details",
        "total_recorded_replacements",
        "total_replacements_in_window",
        "recent_events",
        "events_truncated"
    ],

    "compare_machine_baseline": [
        "baseline_days",
        "recent_hours",
        "sensor_comparisons",
        "baseline_coverage",
        "recent_coverage",
        "reference_method"
    ],

    "get_machine_status": [
        "machine_model",
        "machine_age_years",
        "current_sensor_readings",
        "sensor_data_complete"
    ]
}


def main():

    data = json.loads(
        INPUT_FILE.read_text(encoding="utf-8-sig")
    )

    investigation = data["investigation"]

    original_investigation = deepcopy(investigation)

    checks = []

    def check(name, passed):

        passed = bool(passed)

        checks.append({
            "name": name,
            "passed": passed
        })

        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    print("=" * 65)
    print("MaintAI - Evidence Compressor Reliability Test")
    print("=" * 65)

    evidence = investigation["evidence"]

    # Test every recorded tool result.

    for item in evidence:

        tool = item["tool"]

        original = item["result"]

        compressed = compress_tool_result(
            tool,
            original
        )

        print(f"\nTesting: {tool}")

        check(
            f"{tool}: status preserved",
            compressed.get("status")
            == original.get("status")
        )

        check(
            f"{tool}: tool identity preserved",
            compressed.get("tool")
            == original.get("tool")
        )

        check(
            f"{tool}: simulation time preserved",
            compressed.get("simulation_time")
            == original.get("simulation_time")
        )

        check(
            f"{tool}: limitations preserved",
            compressed.get("limitations")
            == original.get("limitations")
        )

        if "machine_id" in original:

            check(
                f"{tool}: machine ID preserved",
                compressed.get("machine_id")
                == original["machine_id"]
            )

        for field in REQUIRED_FIELDS.get(tool, []):

            check(
                f"{tool}: {field} preserved",
                field in original
                and field in compressed
                and compressed[field] == original[field]
            )

        check(
            f"{tool}: payload does not increase",
            len(compact_json(compressed).encode("utf-8"))
            <= len(compact_json(original).encode("utf-8"))
        )

        payload = build_compact_evidence_payload(item)

        check(
            f"{tool}: evidence ID preserved",
            payload["evidence_id"]
            == item["evidence_id"]
        )

        check(
            f"{tool}: deterministic compression",
            compressed
            == compress_tool_result(tool, original)
        )

        check(
            f"{tool}: valid JSON serialization",
            json.loads(compact_json(payload))
            == payload
        )

    # Verify original evidence remains unchanged.

    print("\nTesting raw evidence integrity")

    check(
        "Original investigation remains unchanged",
        investigation == original_investigation
    )

    # Verify all expected tools were exercised.

    check(
        "All eight diagnostic tools tested",
        {item["tool"] for item in evidence}
        == set(REQUIRED_FIELDS)
    )

    # Verify safe fallback behaviour.

    print("\nTesting fallback behaviour")

    error_result = {
        "status": "error",
        "tool": "predict_failure",
        "error": "Prediction is unavailable."
    }

    check(
        "Failed tool results remain unchanged",
        compress_tool_result(
            "predict_failure",
            error_result
        ) == error_result
    )

    unknown_result = {
        "status": "success",
        "tool": "unknown_tool",
        "value": 123
    }

    check(
        "Unknown tool results remain unchanged",
        compress_tool_result(
            "unknown_tool",
            unknown_result
        ) == unknown_result
    )

    check(
        "Mismatched tool identity remains unchanged",
        compress_tool_result(
            "get_machine_status",
            unknown_result
        ) == unknown_result
    )

    # Verify inconsistent risk scores are not hidden.

    prediction = next(
        item["result"]
        for item in evidence
        if item["tool"] == "predict_failure"
    )

    inconsistent = deepcopy(prediction)

    inconsistent["component_risk_scores"]["comp3"] = 0.1

    compressed_inconsistent = compress_tool_result(
        "predict_failure",
        inconsistent
    )

    check(
        "Conflicting score representations preserved",
        compressed_inconsistent.get(
            "component_risk_scores"
        ) == inconsistent["component_risk_scores"]
        and compressed_inconsistent.get(
            "component_results"
        ) == inconsistent["component_results"]
    )

    # Verify nested output is independent of raw input.

    copied = compress_tool_result(
        "predict_failure",
        prediction
    )

    copied["component_results"][0]["risk_score"] = -1

    check(
        "Compressed output cannot mutate raw prediction",
        investigation == original_investigation
    )

    # Measure overall compression.

    measurement = measure_investigation_compression(
        investigation
    )

    check(
        "Overall evidence size reduced",
        measurement["bytes_saved"] > 0
    )

    total = len(checks)
    passed = sum(item["passed"] for item in checks)
    failed = total - passed

    report = {
        "total_checks": total,
        "passed_checks": passed,
        "failed_checks": failed,
        "pass_rate_percent": round(
            passed / total * 100, 2
        ),
        "compression_measurement": measurement,
        "checks": checks,
        "limitations": [
            "Based on one recorded development scenario.",
            "Field preservation does not establish semantic grounding.",
            "Degraded-data outputs require separate testing.",
            "Byte reduction is not API token reduction."
        ]
    }

    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 65)
    print("EVIDENCE COMPRESSOR TEST SUMMARY")
    print("=" * 65)

    print("Total checks :", total)
    print("Passed checks:", passed)
    print("Failed checks:", failed)

    print(
        "Pass rate    :",
        report["pass_rate_percent"],
        "%"
    )

    print(
        "Compression  :",
        measurement["overall_reduction_percent"],
        "%"
    )

    print("\nResults saved to:")
    print(OUTPUT_FILE)

    if failed:
        print("\nSOME COMPRESSION CHECKS FAILED")
        sys.exit(1)

    print("\nALL COMPRESSION CHECKS PASSED")


if __name__ == "__main__":
    main()
