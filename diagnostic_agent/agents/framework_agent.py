"""Native Responses-based Diagnostic execution with the existing trusted gateway.

Agent Framework owns the entire model/function loop. This application boundary
owns immutable context, evidence, hard budgets and deterministic finalization.
Raw results/narrative are private; use the validated SharedMemory adapter for
delegation, never the underlying Agent.as_tool() narrative.
"""

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import time

from agent_framework import Agent, ChatMiddleware, FunctionTool
from agent_framework.openai import OpenAIChatClient
from dotenv import load_dotenv
from openai import AsyncOpenAI

from diagnostic_agent.agents.diagnostic_prompt import get_diagnostic_system_prompt
from diagnostic_agent.agents.diagnostic_report import build_diagnostic_report
from diagnostic_agent.agents.diagnostic_tool_definitions import get_diagnostic_tool_definitions
from diagnostic_agent.agents.diagnostic_validator import prepare_supervisor_handoff
from diagnostic_agent.agents.evidence_compressor import COMPRESSORS
from diagnostic_agent.tools.tool_gateway import ToolGateway

DEFAULT_REQUEST = "Assess the machine for potential component failure risks within the next 24 hours."


class _ExecutionStopped(RuntimeError):
    """Fixed application code only, never raw provider or tool exception text."""


@dataclass
class _Run:
    gateway: ToolGateway
    max_iterations: int
    active: bool = True
    requests: int = 0
    requested_tools: int = 0
    stop_code: str | None = None
    evidence: list = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    usage: dict = field(default_factory=lambda: {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "usage_available": True,
    })


class _ModelObserver(ChatMiddleware):
    def __init__(self, run):
        self.run = run

    async def process(self, context, call_next):
        run = self.run
        if not run.active or run.stop_code:
            raise _ExecutionStopped(run.stop_code or "investigation_inactive")
        if (context.options or {}).get("tool_choice") == "none":
            run.stop_code = "framework_forced_finalization"
            raise _ExecutionStopped(run.stop_code)
        if run.requests >= run.max_iterations:
            run.stop_code = "model_request_budget_exhausted"
            raise _ExecutionStopped(run.stop_code)
        run.requests += 1
        await call_next()
        response = context.result
        usage = response.usage_details or {}
        for target, source in (("prompt_tokens", "input_token_count"),
                               ("completion_tokens", "output_token_count"),
                               ("total_tokens", "total_token_count")):
            value = usage.get(source)
            if type(value) is int and value >= 0 and run.usage[target] is not None:
                run.usage[target] += value
            else:
                run.usage[target] = None
                run.usage["usage_available"] = False
        calls = [c for m in response.messages for c in m.contents if c.type == "function_call"]
        run.requested_tools += len(calls)
        # Never turn length-limited, failed, malformed or paused provider output
        # into a completed factual investigation, even if it contains some text.
        if response.finish_reason not in ("stop", "tool_calls"):
            run.stop_code = "model_response_incomplete"
            raise _ExecutionStopped(run.stop_code)
        names = {t["function"]["name"] for t in get_diagnostic_tool_definitions()}
        if any(c.name not in names for c in calls):
            run.stop_code = "unknown_tool_requested"
            raise _ExecutionStopped(run.stop_code)


class FrameworkDiagnosticAgent:
    """One fresh native framework Agent and ToolGateway for each investigation.

    Injected async_client/model_id are trusted application/testing dependencies.
    An injected SDK client is caller-owned; the default client is closed here.
    No real maintenance actions exist. Cancellation propagates to the caller.
    """

    def __init__(self, max_tool_calls=20, max_iterations=15, timeout_seconds=180.0,
                 max_output_tokens=2048, *, async_client=None, model_id=None):
        for value in (max_tool_calls, max_iterations, max_output_tokens):
            if type(value) is not int or value < 1:
                raise ValueError("invalid_positive_execution_limit")
        if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
                or timeout_seconds <= 0):
            raise ValueError("invalid_timeout")
        if async_client is not None and (not isinstance(model_id, str) or not model_id.strip()):
            raise ValueError("injected_client_requires_model_id")
        self.max_tool_calls = max_tool_calls
        self.max_iterations = max_iterations
        self.timeout_seconds = float(timeout_seconds)
        self.max_output_tokens = max_output_tokens
        self._sdk = async_client
        self._model_id = model_id

    def _client(self):
        if self._sdk is not None:
            return self._sdk, self._model_id, False
        root = Path(__file__).resolve().parents[1]
        load_dotenv(root / ".env", override=True)
        values = {k: os.getenv(k, "").strip() for k in
                  ("LEHMUS_API_KEY", "LEHMUS_BASE_URL", "LEHMUS_MODEL")}
        if not all(values.values()):
            raise ValueError("missing_local_llm_configuration")
        return AsyncOpenAI(api_key=values["LEHMUS_API_KEY"],
                           base_url=values["LEHMUS_BASE_URL"], max_retries=0,
                           timeout=min(30.0, self.timeout_seconds)), values["LEHMUS_MODEL"], True

    async def _execute(self, run, name, arguments):
        # Framework concurrency is disabled too. The lock additionally protects
        # gateway use if a trusted caller directly invokes two function tools.
        async with run.lock:
            if not run.active or run.stop_code:
                raise _ExecutionStopped(run.stop_code or "investigation_inactive")
            if run.gateway.get_context()["remaining_tool_calls"] <= 0:
                run.stop_code = "tool_call_budget_exhausted"
                raise _ExecutionStopped(run.stop_code)
            original = deepcopy(arguments)
            # The worker may finish after cancellation, but it never owns the
            # evidence list or SharedMemory. Its late result is discarded.
            result = await asyncio.to_thread(run.gateway.execute, name, original)
            if not run.active:
                raise _ExecutionStopped("investigation_inactive")
            evidence = {
                "evidence_id": f"E{len(run.evidence) + 1:03d}",
                "iteration": run.requests, "invocation_index": len(run.evidence) + 1,
                "tool": name, "arguments": original,
                "status": result.get("status"), "result": deepcopy(result),
            }
            run.evidence.append(evidence)
            if result.get("status") == "success":
                # Use the existing explicit compressors directly. The generic
                # helper's size-based fallback can return a full raw response.
                compact = COMPRESSORS[name](result)
            else:
                compact = {"status": "error", "tool": name,
                           "error": "gateway_rejected_or_failed_request"}
            return json.dumps({"evidence_id": evidence["evidence_id"], "tool_result": compact},
                              default=str, allow_nan=False)

    def _build_agent(self, run, sdk, model_id):
        tools = []
        for definition in get_diagnostic_tool_definitions():
            specification = definition["function"]

            def bind(name):
                async def invoke(**arguments):
                    return await self._execute(run, name, arguments)
                return invoke

            tools.append(FunctionTool(name=specification["name"],
                                      description=specification["description"],
                                      func=bind(specification["name"]),
                                      input_model=deepcopy(specification["parameters"])))
        client = OpenAIChatClient(
            async_client=sdk, model=model_id, middleware=[_ModelObserver(run)],
            function_invocation_configuration={
                # Application limits are lower, so framework graceful budget
                # finalization cannot silently masquerade as natural completion.
                "max_iterations": self.max_iterations + 1,
                "max_function_calls": self.max_tool_calls + 1,
                "max_duration_seconds": self.timeout_seconds + 1,
                "allow_concurrent_invocation": False, "include_detailed_errors": False,
                "terminate_on_unknown_calls": True,
            },
        )
        return Agent(client=client, name="DiagnosticAgent", tools=tools,
                     instructions=get_diagnostic_system_prompt(),
                     default_options={"tool_choice": "auto", "max_tokens": self.max_output_tokens,
                                      "store": False})

    async def investigate(self, machine_id, simulation_time, investigation_request=DEFAULT_REQUEST,
                          source_availability=None):
        if not isinstance(investigation_request, str) or not investigation_request.strip():
            raise ValueError("invalid_investigation_request")
        gateway = ToolGateway(machine_id=machine_id, simulation_time=simulation_time,
                              source_availability=deepcopy(source_availability),
                              max_tool_calls=self.max_tool_calls)
        context = gateway.get_context()
        run = _Run(gateway, self.max_iterations)
        started = time.monotonic()
        status, code, narrative, error = "incomplete", "no_final_report", None, None
        sdk, model_id, owned = None, None, False
        try:
            sdk, model_id, owned = self._client()
            agent = self._build_agent(run, sdk, model_id)
            message = ("TRUSTED INVESTIGATION CONTEXT (application controlled):\n"
                       + json.dumps(context) + "\nINVESTIGATION REQUEST:\n" + investigation_request)
            response = await asyncio.wait_for(
                agent.run(message, session=agent.create_session()), timeout=self.timeout_seconds)
            if asyncio.current_task().cancelling():
                raise asyncio.CancelledError
            if time.monotonic() - started >= self.timeout_seconds:
                run.stop_code = "investigation_timeout"
            narrative = response.text
            if run.stop_code:
                code = run.stop_code
                status = "limited" if "budget" in code else "incomplete"
            elif (response.finish_reason != "stop" or not isinstance(narrative, str)
                  or not narrative.strip() or response.user_input_requests):
                code = "missing_or_incomplete_final_response"
            else:
                successful = [e for e in run.evidence if e["status"] == "success"]
                quality = [e["result"] for e in successful if e["tool"] == "validate_sensor_data"]
                predictions = [e for e in successful if e["tool"] == "predict_failure"]
                if not quality:
                    code = "missing_successful_quality_assessment"
                elif quality[-1].get("prediction_allowed") is True and not predictions:
                    code = "missing_successful_prediction"
                elif type(quality[-1].get("prediction_allowed")) is not bool:
                    code = "malformed_quality_assessment"
                else:
                    status, code = "completed", "agent_produced_final_report"
        except asyncio.CancelledError:
            # Do not publish a return envelope or permit worker/state updates.
            raise
        except (TimeoutError, _ExecutionStopped) as caught:
            code = run.stop_code or ("investigation_timeout" if isinstance(caught, TimeoutError)
                                     else "execution_stopped")
            status = "limited" if "budget" in code else "incomplete"
            error = {"error_type": type(caught).__name__, "code": code}
        except Exception as caught:
            status, code = "error", "native_execution_failed"
            error = {"error_type": type(caught).__name__, "code": code}
        finally:
            run.active = False
            if owned and sdk is not None:
                await sdk.close()

        final_context = gateway.get_context()
        successful_count = sum(e["status"] == "success" for e in run.evidence)
        result = {
            "agent": "DiagnosticAgent", "execution_backend": "microsoft_agent_framework_responses",
            "status": status, "report_validation_status": "not_validated", "model_id": model_id,
            "machine_id": context["machine_id"], "simulation_time": context["simulation_time"],
            "investigation_request": investigation_request,
            "source_availability": context["source_availability"], "termination_reason": code,
            "diagnostic_report": narrative, "evidence": deepcopy(run.evidence),
            "execution_history": gateway.get_execution_history(),
            "metrics": {
                "execution_time_seconds": round(time.monotonic() - started, 3),
                "iterations": run.requests, "iteration_semantics": "framework_model_round_trips",
                "llm_requests": run.requests, "tool_calls_used": final_context["tool_calls_used"],
                "tool_requests_observed": run.requested_tools,
                "successful_tool_calls": successful_count,
                "failed_tool_calls": len(run.evidence) - successful_count,
                "remaining_tool_calls": final_context["remaining_tool_calls"],
                "token_usage": run.usage,
            }, "error": error,
        }
        try:
            report = build_diagnostic_report(result)
            # prepare_supervisor_handoff calls validate_diagnostic_report against
            # the ORIGINAL raw evidence before stripping unrestricted narrative.
            handoff = prepare_supervisor_handoff(report, result)
            validation = handoff["validation"]
            result.update(structured_report=report, report_validation=validation,
                          report_validation_status=("structured_facts_validated"
                                                    if validation["status"] == "valid" else "invalid"),
                          supervisor_handoff=handoff)
        except Exception as caught:
            result.update(structured_report=None, report_validation=None,
                          report_validation_status="error",
                          supervisor_handoff={"status": "blocked", "trusted_report": None,
                                              "human_approval_required": True,
                                              "error_type": type(caught).__name__})
        return result
