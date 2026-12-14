"""Offline native Responses execution: real framework/gateway, deterministic tools."""

import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import threading

import pytest

pytest.importorskip("agent_framework", reason="requires the isolated framework environment")
import httpx2
from openai import AsyncOpenAI
from agent_framework import Agent

from diagnostic_agent.agents.framework_agent import FrameworkDiagnosticAgent, _Run
from diagnostic_agent.agents.diagnostic_validator import validate_diagnostic_report
from diagnostic_agent.tools import tool_gateway as gateway_module
from diagnostic_agent.tools.tool_gateway import ToolGateway, TOOL_REGISTRY
from orchestration import SharedMemory, TaskStatus
from orchestration.native_diagnostic import build_native_diagnostic_tool

ROOT = Path(__file__).resolve().parents[1]
TIME = "2015-12-15 14:00:00"
PRIVATE = "PRIVATE_NARRATIVE_OR_ARGUMENT_MUST_NOT_BE_SHARED"


@pytest.fixture
def tool_fixtures(monkeypatch):
    raw = json.loads((ROOT / "diagnostic_agent/results/agent_evaluation/scenario_runs/20261212_193601_190913/DEV02_repeat_01.json").read_text())
    records = {e["tool"]: deepcopy(e) for e in raw["investigation"]["evidence"]}
    observed = []

    def quality(**kwargs):
        result = deepcopy(records["validate_sensor_data"]["result"])
        available = kwargs["source_availability"]
        configs = [c for c, sources in {
            "A_full": ("telemetry", "errors", "maintenance", "metadata"),
            "B_no_errors": ("telemetry", "maintenance", "metadata"),
            "C_sensors_only": ("telemetry",),
        }.items() if all(available[s] for s in sources)]
        result.update(eligible_configurations=configs, prediction_allowed=bool(configs),
                      recommended_configuration=configs[0] if configs else None,
                      screening_only=configs == ["C_sensors_only"],
                      data_quality_status=("complete" if configs and configs[0] == "A_full" else
                                           "screening_only" if configs == ["C_sensors_only"] else
                                           "degraded" if configs else "prediction_blocked"))
        for source, value in available.items():
            result["source_checks"][source].update(available_in_scenario=value, usable=value)
        return result

    monkeypatch.setattr(gateway_module, "validate_sensor_data", quality)
    for name in TOOL_REGISTRY:
        def bind(tool_name):
            def function(**kwargs):
                observed.append((tool_name, deepcopy(kwargs)))
                if tool_name == "validate_sensor_data": return quality(**kwargs)
                result = deepcopy(records[tool_name]["result"])
                if tool_name == "predict_failure":
                    result["configuration"] = kwargs["configuration"]
                    result["screening_only"] = kwargs["configuration"] == "C_sensors_only"
                return result
            return function
        monkeypatch.setitem(TOOL_REGISTRY[name], "function", bind(name))
    return records, observed


class ScriptedResponses:
    """Only the provider is mocked; framework execution and validation are real."""
    def __init__(self, turns):
        self.turns = list(turns)
        self.requests = []

    async def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        assert body["model"] == "offline-placeholder"
        assert body.get("tool_choice", "auto") == "auto"
        assert body.get("stream", False) is False
        turn = self.turns.pop(0)
        if callable(turn): return await turn(request)
        if isinstance(turn, dict): return httpx2.Response(200, json=turn)
        if isinstance(turn, list):
            output = [{"type": "function_call", "id": f"fc_{len(self.requests)}_{i}",
                       "call_id": f"call_{len(self.requests)}_{i}", "name": name,
                       "arguments": args if isinstance(args, str) else json.dumps(args)}
                      for i, (name, args) in enumerate(turn)]
        else:
            output = [{"type": "message", "id": "message_final", "role": "assistant",
                       "status": "completed", "content": [{"type": "output_text", "text": turn,
                                                               "annotations": []}]}]
        return httpx2.Response(200, json={
            "id": f"resp_{len(self.requests)}", "object": "response", "created_at": 0,
            "status": "completed", "model": "offline-placeholder", "output": output,
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        })


async def execute(turns, *, availability=None, **options):
    provider = ScriptedResponses(turns)
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
        async with AsyncOpenAI(api_key="offline-placeholder", base_url="https://example.invalid/v1",
                               http_client=http, max_retries=0) as sdk:
            agent = FrameworkDiagnosticAgent(async_client=sdk, model_id="offline-placeholder", **options)
            result = await agent.investigate(11, TIME, source_availability=availability)
    return result, provider


def quality_prediction(configuration="A_full"):
    return [[("validate_sensor_data", {})], [("predict_failure", {"configuration": configuration})]]


def test_native_agent_and_all_eight_schemas(tool_fixtures):
    async def run():
        async with AsyncOpenAI(api_key="offline-placeholder") as sdk:
            owner = FrameworkDiagnosticAgent(async_client=sdk, model_id="offline-placeholder")
            state = _Run(ToolGateway(11, TIME), 15)
            agent = owner._build_agent(state, sdk, "offline-placeholder")
            assert isinstance(agent, Agent)
            tools = agent.default_options["tools"]
            assert {t.name for t in tools} == set(TOOL_REGISTRY)
            for tool in tools:
                schema = tool.parameters()
                assert set(schema["properties"]) == set(TOOL_REGISTRY[tool.name]["arguments"])
                assert schema["additionalProperties"] is False
                assert not {"machine_id", "timestamp", "simulation_time", "as_of", "source_availability"} & set(schema["properties"])
    asyncio.run(run())


@pytest.mark.parametrize("order", [
    ["get_machine_status", "get_sensor_trends", "get_error_history", "get_maintenance_history", "compare_machine_baseline", "get_component_signature"],
    ["get_component_signature", "get_maintenance_history", "get_error_history", "get_sensor_trends", "compare_machine_baseline", "get_machine_status"],
])
def test_framework_selects_order_and_preserves_original_evidence(tool_fixtures, order):
    records, observed = tool_fixtures
    turns = quality_prediction() + [[(name, records[name]["arguments"]) for name in order]] + [PRIVATE]
    result, provider = asyncio.run(execute(turns))
    assert result["status"] == "completed", result["error"]
    assert result["report_validation"]["status"] == "valid"
    assert result["supervisor_handoff"]["status"] == "ready"
    assert validate_diagnostic_report(result["structured_report"], result)["status"] == "valid"
    assert [e["tool"] for e in result["evidence"]] == ["validate_sensor_data", "predict_failure", *order]
    for index, evidence in enumerate(result["evidence"], 1):
        assert evidence["evidence_id"] == f"E{index:03d}"
        assert evidence["invocation_index"] == index
        assert evidence["result"]["tool"] == evidence["tool"]
        assert evidence["result"]["execution_time_ms"] == records[evidence["tool"]]["result"]["execution_time_ms"]
    assert len(result["execution_history"]) == 8
    assert result["metrics"]["llm_requests"] == len(provider.requests) == 4
    assert result["metrics"]["tool_requests_observed"] == 8
    assert result["metrics"]["token_usage"]["total_tokens"] == 60
    for name, kwargs in observed:
        assert kwargs["as_of"] == TIME
        if name != "get_component_signature":
            assert kwargs["timestamp"] == TIME and kwargs["machine_id"] == 11
    serialized_requests = json.dumps(provider.requests)
    assert '"arguments": {"private"' not in serialized_requests
    assert "gateway_execution_time_ms" not in serialized_requests


@pytest.mark.parametrize("tool_name,arguments", [
    ("validate_sensor_data", {"machine_id": 999}),
    ("predict_failure", {"configuration": "invalid"}),
    ("get_sensor_trends", {"lookback_hours": True}),
    ("get_error_history", {"as_of": PRIVATE}),
    ("get_maintenance_history", {"component": "physical_pump"}),
    ("get_component_signature", {"source_availability": {"telemetry": True}}),
])
def test_invalid_tool_arguments_never_reach_gateway(tool_fixtures, tool_name, arguments):
    async def run():
        async with AsyncOpenAI(api_key="offline-placeholder") as sdk:
            owner = FrameworkDiagnosticAgent(async_client=sdk, model_id="offline-placeholder")
            state = _Run(ToolGateway(11, TIME), 15)
            agent = owner._build_agent(state, sdk, "offline-placeholder")
            function = next(t for t in agent.default_options["tools"] if t.name == tool_name)
            with pytest.raises((TypeError, ValueError)):
                await function.invoke(arguments=arguments)
            assert not state.evidence
            assert state.gateway.get_context()["tool_calls_used"] == 0
    asyncio.run(run())


@pytest.mark.parametrize("name,arguments", [
    ("get_sensor_trends", {"lookback_hours": 169}),
    ("compare_machine_baseline", {"baseline_days": 0}),
])
def test_gateway_rejects_numeric_bounds_and_records_failed_attempt(tool_fixtures, name, arguments):
    async def run():
        async with AsyncOpenAI(api_key="offline-placeholder") as sdk:
            owner = FrameworkDiagnosticAgent(async_client=sdk, model_id="offline-placeholder")
            state = _Run(ToolGateway(11, TIME), 15)
            agent = owner._build_agent(state, sdk, "offline-placeholder")
            function = next(t for t in agent.default_options["tools"] if t.name == name)
            output = await function.invoke(arguments=arguments, skip_parsing=True)
            assert json.loads(output)["tool_result"]["status"] == "error"
            assert state.gateway.get_context()["tool_calls_used"] == 1
            assert state.evidence[0]["arguments"] == arguments
            assert state.evidence[0]["status"] == "error"
            assert tool_fixtures[1] == []
    asyncio.run(run())


def test_framework_rejects_malformed_arguments_and_recovers(tool_fixtures):
    result, _ = asyncio.run(execute([[("predict_failure", "not json")]] + quality_prediction() + [PRIVATE]))
    assert result["status"] == "completed"
    assert result["metrics"]["tool_requests_observed"] == 3
    assert result["metrics"]["tool_calls_used"] == 2
    assert len(result["evidence"]) == 2  # Invalid schema attempt did not execute a gateway tool.


@pytest.mark.parametrize("availability,configuration", [
    ({"errors": False}, "B_no_errors"),
    ({"errors": False, "maintenance": False, "metadata": False}, "C_sensors_only"),
])
def test_fallback_and_screening_handoff(tool_fixtures, availability, configuration):
    result, _ = asyncio.run(execute(quality_prediction(configuration) + [PRIVATE], availability=availability))
    assert result["status"] == "completed"
    assert result["supervisor_handoff"]["status"] == "ready"
    memory = SharedMemory(); iid = memory.create_investigation(11, TIME, availability)
    task = memory.start_diagnostic_task(iid); memory.record_diagnostic_result(iid, task, result)
    assert memory.maintenance_input(iid)["validated_findings"]["prediction"]["configuration"] == configuration


def test_source_restrictions_and_ineligible_configuration_enforced(tool_fixtures):
    result, _ = asyncio.run(execute([
        [("validate_sensor_data", {})], [("get_error_history", {})],
        [("predict_failure", {"configuration": "A_full"})],
        [("predict_failure", {"configuration": "B_no_errors"})], PRIVATE,
    ], availability={"errors": False}))
    assert [e["status"] for e in result["evidence"]] == ["success", "error", "error", "success"]
    assert result["status"] == "completed"
    assert result["supervisor_handoff"]["status"] == "ready"


def test_prediction_blocked_is_completed_quality_assessment_not_machine_safety(tool_fixtures):
    result, _ = asyncio.run(execute([[("validate_sensor_data", {})], PRIVATE], availability={"telemetry": False}))
    assert result["status"] == "completed"
    assert result["supervisor_handoff"]["status"] == "ready"
    assert result["structured_report"]["prediction"]["status"] == "not_assessed"
    assert result["structured_report"]["assessment"]["machine_safety_established"] is False


@pytest.mark.parametrize("turns", [[PRIVATE], [[("validate_sensor_data", {})], PRIVATE], [""]])
def test_missing_required_evidence_or_final_text_blocks_handoff(tool_fixtures, turns):
    result, _ = asyncio.run(execute(turns))
    assert result["status"] != "completed"
    assert result["supervisor_handoff"]["status"] == "blocked"


def test_tool_budget_cannot_force_completed_finalization(tool_fixtures):
    result, _ = asyncio.run(execute(quality_prediction() + [[("get_component_signature", {})], PRIVATE], max_tool_calls=2))
    assert result["status"] == "limited"
    assert len(result["evidence"]) == 2
    assert result["supervisor_handoff"]["status"] == "blocked"


def test_model_request_budget_enforced(tool_fixtures):
    result, provider = asyncio.run(execute(quality_prediction() + [PRIVATE], max_iterations=2))
    assert len(provider.requests) == 2
    assert result["status"] == "limited"
    assert result["supervisor_handoff"]["status"] == "blocked"


def test_framework_error_limit_cannot_masquerade_as_completion(tool_fixtures):
    invalid = [[("predict_failure", {"configuration": "invalid"})]] * 3
    result, _ = asyncio.run(execute(quality_prediction() + invalid + [PRIVATE]))
    assert result["status"] != "completed"
    assert result["supervisor_handoff"]["status"] == "blocked"


@pytest.mark.parametrize("turn", [
    [("unauthorized_tool", {})],
    {"id": "resp_bad", "object": "response", "status": "incomplete", "output": [],
     "incomplete_details": {"reason": "max_output_tokens"}},
    {"id": "resp_bad", "object": "response", "status": "failed", "output": []},
])
def test_malformed_or_incomplete_provider_results_fail_closed(tool_fixtures, turn):
    result, _ = asyncio.run(execute([turn]))
    assert result["status"] != "completed"
    assert result["supervisor_handoff"]["status"] == "blocked"


def test_timeout_and_exception_messages_are_sanitized(tool_fixtures):
    async def slow(request):
        await asyncio.sleep(10)
    result, _ = asyncio.run(execute([slow], timeout_seconds=0.02))
    assert result["status"] == "incomplete"
    assert result["termination_reason"] == "investigation_timeout"
    async def broken(request): raise httpx2.ReadError(PRIVATE)
    result, _ = asyncio.run(execute([broken]))
    assert result["status"] == "error"
    assert PRIVATE not in json.dumps(result)


def test_native_shared_memory_tool_returns_only_curated_facts(tool_fixtures):
    async def run():
        provider = ScriptedResponses(quality_prediction() + [PRIVATE])
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
            async with AsyncOpenAI(api_key="offline-placeholder", http_client=http, max_retries=0) as sdk:
                memory = SharedMemory(); iid = memory.create_investigation(11, TIME)
                factory = lambda: FrameworkDiagnosticAgent(async_client=sdk, model_id="offline-placeholder")
                tool = build_native_diagnostic_tool(memory, iid, diagnostic_factory=factory)
                assert not tool.parameters().get("properties")
                output = await tool.invoke(arguments={}, skip_parsing=True)
                assert json.loads(output) == memory.maintenance_input(iid)
                assert PRIVATE not in output
                assert "llm_interpretation" not in output and "arguments" not in output
                assert memory.get_snapshot(iid).diagnostic.task_status == TaskStatus.FINISHED
    asyncio.run(run())


def test_cancelled_gateway_worker_cannot_update_memory_late(tool_fixtures, monkeypatch):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = TOOL_REGISTRY["validate_sensor_data"]["function"]
    def blocked(**kwargs):
        started.set()
        try:
            assert release.wait(5)
            return original(**kwargs)
        finally: finished.set()
    monkeypatch.setitem(TOOL_REGISTRY["validate_sensor_data"], "function", blocked)
    async def run():
        provider = ScriptedResponses([[('validate_sensor_data', {})], PRIVATE])
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
            async with AsyncOpenAI(api_key="offline-placeholder", http_client=http, max_retries=0) as sdk:
                memory = SharedMemory(); iid = memory.create_investigation(11, TIME)
                factory = lambda: FrameworkDiagnosticAgent(async_client=sdk, model_id="offline-placeholder")
                tool = build_native_diagnostic_tool(memory, iid, diagnostic_factory=factory)
                pending = asyncio.create_task(tool.invoke(arguments={}, skip_parsing=True))
                try:
                    while not started.is_set(): await asyncio.sleep(0.005)
                    pending.cancel()
                    with pytest.raises(asyncio.CancelledError): await pending
                    assert memory.get_snapshot(iid).diagnostic.task_status == TaskStatus.FAILED
                    replacement = memory.start_diagnostic_task(iid)
                    snapshot = memory.export_snapshot(iid)
                    release.set()
                    while not finished.is_set(): await asyncio.sleep(0.005)
                    await asyncio.sleep(0)
                    assert memory.export_snapshot(iid) == snapshot
                    assert memory.get_snapshot(iid).diagnostic.task_id == replacement
                finally: release.set()
    asyncio.run(run())


def test_superseded_native_result_cannot_overwrite_new_attempt(tool_fixtures):
    result, _ = asyncio.run(execute(quality_prediction() + [PRIVATE]))
    async def run():
        memory = SharedMemory(); iid = memory.create_investigation(11, TIME)
        class Superseded:
            async def investigate(self, **kwargs):
                task = memory.get_snapshot(iid).diagnostic.task_id
                memory.record_diagnostic_failure(iid, task, RuntimeError())
                memory.start_diagnostic_task(iid)
                return result
        tool = build_native_diagnostic_tool(memory, iid, diagnostic_factory=Superseded)
        output = await tool.invoke(arguments={}, skip_parsing=True)
        assert json.loads(output)["status"] == "blocked"
        assert memory.get_snapshot(iid).diagnostic.task_status == TaskStatus.RUNNING
        assert memory.get_snapshot(iid).diagnostic.validated_findings is None
    asyncio.run(run())


@pytest.mark.parametrize("options", [{"max_tool_calls": True}, {"max_iterations": 0},
                                     {"timeout_seconds": float("nan")}, {"max_output_tokens": -1}])
def test_invalid_bounds(options):
    with pytest.raises(ValueError): FrameworkDiagnosticAgent(**options)


def test_standalone_agent_source_is_unchanged():
    path = ROOT / "diagnostic_agent/agents/diagnostic_agent.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "2a3760db62e958a1b8149d34ee8d1191d1a81da7dca5aaea9efb28877cdf064c"
