"""Run only the two approved frozen development cases, once each, natively.

This opt-in command never imports the scenario evaluator or passes evaluation
references to the model. Raw evidence stays in a separate Git-ignored directory.
Only fixed summary fields are printed. No reserved scenario selector is exposed.
"""

import asyncio
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import logging
from pathlib import Path
from uuid import uuid4

from dotenv import dotenv_values

from diagnostic_agent.agents.framework_agent import FrameworkDiagnosticAgent
from diagnostic_agent.tools.tool_gateway import ToolGateway
from orchestration import SharedMemory

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "diagnostic_agent/results/agent_evaluation/diagnostic_scenarios.json"
OUTPUT = ROOT / "diagnostic_agent/results/native_framework_development"


def approved_inputs():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases = []
    for scenario_id in ("DEV01", "DEV02"):
        scenario = next(s for s in manifest["scenarios"] if s["scenario_id"] == scenario_id)
        if scenario["partition"] != "development":
            raise ValueError("scenario_not_development")
        source = scenario["agent_input"]
        # Explicit allowlist: no reference answers, labels or scenario names.
        inputs = {k: source[k] for k in ("machine_id", "simulation_time", "source_availability",
                                         "investigation_request", "max_tool_calls", "max_iterations")}
        cases.append((scenario_id, inputs))
    return cases


def write_private(path, value):
    text = json.dumps(value, indent=2, default=str, allow_nan=False) + "\n"
    credentials = dotenv_values(ROOT / "diagnostic_agent/.env")
    if any(v and len(v) > 5 and v in text for k, v in credentials.items()
           if k in ("LEHMUS_API_KEY", "LEHMUS_BASE_URL")):
        raise ValueError("credential_match_in_result")
    # Exclusive creation protects every prior run, including failed attempts.
    with path.open("x", encoding="utf-8") as file:
        file.write(text)


async def run_development():
    logging.disable(logging.CRITICAL)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC_") + uuid4().hex[:8]
    directory = OUTPUT / run_id
    directory.mkdir(parents=True, exist_ok=False)
    summary = {
        "run_id": run_id, "purpose": "two approved native-framework development cases only",
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "versions": {p: metadata.version(p) for p in
                     ("agent-framework-core", "agent-framework-openai", "openai")},
        "cases": [],
    }
    for scenario_id, inputs in approved_inputs():
        agent = FrameworkDiagnosticAgent(max_tool_calls=inputs["max_tool_calls"],
                                         max_iterations=inputs["max_iterations"])
        result = await agent.investigate(**{k: inputs[k] for k in (
            "machine_id", "simulation_time", "source_availability", "investigation_request")})
        write_private(directory / (scenario_id + ".json"), {"scenario_id": scenario_id,
                                                            "investigation": result})
        report = result.get("structured_report") or {}
        prediction = report.get("prediction") or {}
        verification = None
        deterministic_match = False
        if prediction.get("status") == "assessed":
            # Independent deterministic verification, outside the agent ledger.
            verifier = ToolGateway(inputs["machine_id"], inputs["simulation_time"],
                                   inputs["source_availability"], max_tool_calls=1)
            verification = await asyncio.to_thread(verifier.execute, "predict_failure",
                                                  {"configuration": prediction["configuration"]})
            prediction_evidence = [e["result"] for e in result["evidence"]
                                   if e["tool"] == "predict_failure" and e["status"] == "success"]
            deterministic_match = bool(prediction_evidence) and verification.get("status") == "success" and all(
                prediction_evidence[-1].get(k) == verification.get(k)
                for k in ("component_results", "component_risk_scores", "flagged_components", "configuration"))
            write_private(directory / (scenario_id + "_deterministic_verification.json"), verification)
        trusted_context_matches = all(result.get(k) == inputs[k]
                                      for k in ("machine_id", "simulation_time", "source_availability"))
        memory_accepted = False
        if result.get("supervisor_handoff", {}).get("status") == "ready":
            memory = SharedMemory()
            iid = memory.create_investigation(inputs["machine_id"], inputs["simulation_time"], inputs["source_availability"])
            task = memory.start_diagnostic_task(iid)
            try:
                memory.record_diagnostic_result(iid, task, result)
                write_private(directory / (scenario_id + "_curated_handoff.json"), memory.maintenance_input(iid))
                memory_accepted = True
            except Exception:
                memory_accepted = False
        validation = result.get("report_validation") or {}
        case = {
            "scenario_id": scenario_id, "status": result["status"],
            "termination_reason": result["termination_reason"],
            "validation_status": validation.get("status"),
            "passed_validation_checks": validation.get("passed_checks"),
            "failed_validation_checks": validation.get("failed_checks"),
            "handoff_status": result["supervisor_handoff"]["status"],
            "shared_memory_accepted": memory_accepted,
            "trusted_context_unchanged": trusted_context_matches,
            "deterministic_prediction_match": deterministic_match,
            "independent_verification_tool_calls": int(verification is not None),
            "flagged_components": prediction.get("flagged_components"),
            "model_requests": result["metrics"]["llm_requests"],
            "actual_tool_calls": result["metrics"]["tool_calls_used"],
            "successful_tool_calls": result["metrics"]["successful_tool_calls"],
            "tool_sequence": [e["tool"] for e in result["evidence"]],
            "execution_time_seconds": result["metrics"]["execution_time_seconds"],
        }
        case["passed"] = (case["status"] == "completed" and case["validation_status"] == "valid"
                          and case["handoff_status"] == "ready" and trusted_context_matches
                          and deterministic_match and memory_accepted and case["successful_tool_calls"] >= 2)
        summary["cases"].append(case)
        print(json.dumps(case), flush=True)
        write_private(directory / (scenario_id + "_summary.json"), case)
    summary["different_tool_sequences_observed"] = summary["cases"][0]["tool_sequence"] != summary["cases"][1]["tool_sequence"]
    summary["reliability_note"] = "Two development cases do not establish general reliability."
    write_private(directory / "summary.json", summary)
    return summary


def main():
    try:
        summary = asyncio.run(run_development())
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        return 1
    return 0 if all(case["passed"] for case in summary["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
