"""Opt-in DEV01/DEV02 Supervisor runs; no maintenance substitute or reserved cases."""

import asyncio
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import logging
from pathlib import Path
from uuid import uuid4

from dotenv import dotenv_values
from supervisor_agent import SupervisorAgent

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "diagnostic_agent/results/agent_evaluation/diagnostic_scenarios.json"
OUTPUT = ROOT / "supervisor_agent/results/development"


def approved_inputs():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    result = []
    for sid in ("DEV01", "DEV02"):
        scenario = next(s for s in manifest["scenarios"] if s["scenario_id"] == sid)
        if scenario["partition"] != "development": raise ValueError("non_development_case")
        source = scenario["agent_input"]
        result.append((sid, {k: source[k] for k in (
            "machine_id", "simulation_time", "source_availability", "investigation_request")}))
    return result


def write_private(path, value):
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    secrets = dotenv_values(ROOT / "diagnostic_agent/.env")
    if any(v and len(v) > 5 and v in text for k, v in secrets.items()
           if k in ("LEHMUS_API_KEY", "LEHMUS_BASE_URL")):
        raise ValueError("credential_match_in_result")
    with path.open("x", encoding="utf-8") as file: file.write(text)


async def run_development():
    logging.disable(logging.CRITICAL)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC_") + uuid4().hex[:8]
    directory = OUTPUT / run_id
    directory.mkdir(parents=True, exist_ok=False)
    summary = {"run_id": run_id, "purpose": "two approved Supervisor development cases only",
               "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
               "versions": {p: metadata.version(p) for p in
                            ("agent-framework-core", "agent-framework-openai", "openai")},
               "maintenance_implementation": "unavailable", "cases": []}
    for sid, inputs in approved_inputs():
        # Default dependencies are real native Diagnostic execution and no
        # Maintenance implementation. No fixtures or evaluation references.
        supervisor = SupervisorAgent()
        result = await supervisor.investigate(inputs["machine_id"], inputs["simulation_time"],
            objective=inputs["investigation_request"], source_availability=inputs["source_availability"])
        write_private(directory / (sid + ".json"), result)
        view, execution = result["state"], result["execution"]
        diagnostic = view["diagnostic"]
        findings = diagnostic["validated_findings"]
        case = {"scenario_id": sid, "status": result["status"], "outcome_code": result["outcome_code"],
                "actual_supervisor_tools": [t["tool"] for t in execution["routing"]],
                "specialist_attempts": execution["specialist_invocations"],
                "handoff_status": diagnostic["handoff_status"],
                "validation_summary": diagnostic["validation_summary"],
                "trusted_context_unchanged": view["context"] == {k: inputs[k] for k in (
                    "machine_id", "simulation_time", "source_availability")},
                "flagged_components": findings["assessment"]["flagged_components"] if findings else None,
                "supervisor_model_requests": execution["supervisor_model_requests"],
                "supervisor_tool_requests": execution["supervisor_tool_requests"],
                "supervisor_tool_invocations": execution["supervisor_tool_invocations"],
                "diagnostic_attempts": execution["diagnostic_attempts"],
                "maintenance_attempts": execution["maintenance_attempts"],
                "token_usage": execution["token_usage"], "elapsed_seconds": execution["elapsed_seconds"],
                "safety": result["safety"], "state_revision": view["revision"],
                "state_event_types": [e["event_type"] for e in view["events"]]}
        case["passed"] = (result["status"] == "completed" and diagnostic["handoff_status"] == "ready"
            and case["trusted_context_unchanged"] and result["safety"]["actions_executed"] is False
            and result["safety"]["machine_safety_established"] is False
            and result["safety"]["human_approval_required"] is True
            and view["maintenance"]["proposed_plan"] is None
            and result["outcome_code"] in ("monitoring_recommended", "further_evidence_required",
                                            "maintenance_planning_unavailable", "prediction_blocked"))
        write_private(directory / (sid + "_summary.json"), case)
        summary["cases"].append(case)
        print(json.dumps(case), flush=True)
    summary["reliability_note"] = "Two development cases do not establish reliability; Maintenance Agent remains unavailable."
    write_private(directory / "summary.json", summary)
    return summary


def main():
    try: result = asyncio.run(run_development())
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        return 1
    return 0 if all(case["passed"] for case in result["cases"]) else 1


if __name__ == "__main__": raise SystemExit(main())
