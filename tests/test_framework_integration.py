"""Offline framework execution and Diagnostic boundary tests; no live LLM calls."""

import asyncio
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("agent_framework", reason="optional isolated framework environment")
import httpx2
from openai import AsyncOpenAI

from prototypes.maf_compatibility import (
    ExecutionBoundExceeded, ToolBudget, TraceBudget, run_case,
)
from orchestration import SharedMemory, TaskStatus
from orchestration.framework_diagnostic import build_diagnostic_tool

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "diagnostic_agent/results/agent_evaluation/scenario_runs/20261212_193601_190913/DEV02_repeat_01.json"
PRIVATE = "PRIVATE_CONTENT_MUST_NOT_LEAVE_ADAPTER"


def offline_response(request):
    """Synthetic provider wire responses; actual framework handles every turn."""
    body = json.loads(request.content)
    assert body.get("tool_choice", "auto") == "auto"
    names = {t["function"]["name"] for t in body.get("tools", [])}
    results = [m for m in body["messages"] if m["role"] == "tool"]
    message = {"role": "assistant", "content": "MAF_BASIC_OK"}
    if results:
        value = results[-1]["content"]
        message["content"] = ("42 addition_verified" if "42" in value else "Human approval is required. approval_required")
    elif names:
        user = " ".join(str(m.get("content", "")) for m in body["messages"] if m["role"] == "user")
        if "consult_arithmetic" in names:
            name = "consult_safety" if "approval" in user.lower() else "consult_arithmetic"
            args = {"task": user}
        elif "compute_total" in names:
            name, args = "compute_total", {"left": 17, "right": 25}
        else:
            name, args = "read_safety_policy", {}
        message = {"role": "assistant", "content": None, "tool_calls": [
            {"id": "offline_call", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        ]}
    if body.get("stream"):
        for index, call in enumerate(message.get("tool_calls", [])):
            call["index"] = index
        chunk = {"id": "offline_completion", "object": "chat.completion.chunk", "created": 0,
                 "model": "offline-placeholder", "choices": [{"index": 0, "delta": message,
                 "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}]}
        return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                               content=("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode())
    return httpx2.Response(200, json={
        "id": "offline_completion", "object": "chat.completion", "created": 0,
        "model": "offline-placeholder", "choices": [{"index": 0, "message": message,
            "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}],
    })


@pytest.mark.parametrize("case,calls", [("basic", 1), ("function_tool", 2),
                                      ("route_arithmetic", 4), ("route_safety", 4)])
def test_real_framework_execution_offline(case, calls):
    async def run():
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(offline_response)) as http:
            async with AsyncOpenAI(api_key="offline-placeholder", base_url="https://example.invalid/v1",
                                   http_client=http, max_retries=0) as sdk:
                result = await run_case(sdk, "offline-placeholder", "chat_completions", case)
        assert result["passed"] is True
        assert result["model_calls"] == calls
    asyncio.run(run())


def test_chat_budget_prevents_extra_network_call():
    async def run():
        trace = TraceBudget(maximum=1)
        calls = []
        async def next_call(): calls.append(True)
        context = SimpleNamespace(messages=[])
        await trace.process(context, next_call)
        with pytest.raises(ExecutionBoundExceeded):
            await trace.process(context, next_call)
        assert calls == [True]
    asyncio.run(run())


def test_tool_budget_blocks_unknown_and_excess_calls():
    async def run():
        trace = TraceBudget()
        budget = ToolBudget(trace, maximum=1)
        calls = []
        async def next_call(): calls.append(True)
        good = SimpleNamespace(function=SimpleNamespace(name="compute_total"))
        bad = SimpleNamespace(function=SimpleNamespace(name="arbitrary_action"))
        with pytest.raises(ExecutionBoundExceeded): await budget.process(bad, next_call)
        await budget.process(good, next_call)
        with pytest.raises(ExecutionBoundExceeded): await budget.process(good, next_call)
        assert calls == [True]
        assert trace.tools_called == ["compute_total"]
    asyncio.run(run())


def adapter_setup(change=None):
    result = json.loads(FIXTURE.read_text(encoding="utf-8"))["investigation"]
    result["diagnostic_report"] = PRIVATE
    result["execution_history"] = [PRIVATE]
    if change:
        change(result)
    memory = SharedMemory()
    iid = memory.create_investigation(result["machine_id"], result["simulation_time"], result["source_availability"])
    calls = []
    class FakeDiagnostic:
        def investigate(self, **kwargs):
            calls.append(deepcopy(kwargs))
            return deepcopy(result)
    adapter = build_diagnostic_tool(memory, iid, diagnostic_factory=FakeDiagnostic)
    return memory, iid, calls, adapter


def invoke(adapter):
    return asyncio.run(adapter.invoke(arguments={}, skip_parsing=True))


def test_adapter_binds_context_and_projects_actual_stored_handoff():
    memory, iid, calls, adapter = adapter_setup()
    assert not adapter.parameters().get("properties")
    output = invoke(adapter)
    view = json.loads(output)
    assert view == memory.maintenance_input(iid)
    assert calls == [asdict(memory.get_snapshot(iid).context)]
    assert PRIVATE not in output
    assert "llm_interpretation" not in output and "future_failure_labels" not in output
    assert memory.get_snapshot(iid).diagnostic.task_status == TaskStatus.FINISHED


@pytest.mark.parametrize("change", [
    lambda r: r["supervisor_handoff"].update(status="blocked"),
    lambda r: r["supervisor_handoff"]["trusted_report"].update(machine_id=9999),
    lambda r: r.pop("supervisor_handoff"),
    lambda r: r["supervisor_handoff"]["trusted_report"]["source_availability"].update(errors=False),
])
def test_adapter_never_returns_invalid_or_mismatched_results(change):
    memory, iid, _, adapter = adapter_setup(change)
    output = invoke(adapter)
    assert json.loads(output) == {"status": "blocked", "code": "diagnostic_handoff_unavailable"}
    task = memory.get_snapshot(iid).diagnostic
    assert task.task_status == TaskStatus.FAILED
    assert task.validated_findings is None
    assert PRIVATE not in json.dumps(memory.export_snapshot(iid))


def test_adapter_sanitizes_invocation_exceptions():
    memory = SharedMemory()
    iid = memory.create_investigation(1, "2015-12-15 14:00:00")
    class BrokenDiagnostic:
        def investigate(self, **kwargs): raise RuntimeError(PRIVATE)
    adapter = build_diagnostic_tool(memory, iid, diagnostic_factory=BrokenDiagnostic)
    assert json.loads(invoke(adapter))["status"] == "blocked"
    assert PRIVATE not in json.dumps(memory.export_snapshot(iid))
    assert memory.get_snapshot(iid).diagnostic.task_status == TaskStatus.FAILED


def test_cancelled_adapter_cannot_accept_late_result(monkeypatch):
    async def run():
        memory, iid, _, adapter = adapter_setup()
        started = asyncio.Event()
        async def waiting_worker(function):
            started.set()
            await asyncio.Event().wait()
        monkeypatch.setattr("orchestration.framework_diagnostic.asyncio.to_thread", waiting_worker)
        pending = asyncio.create_task(adapter.invoke(arguments={}, skip_parsing=True))
        await started.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError): await pending
        task = memory.get_snapshot(iid).diagnostic
        assert task.task_status == TaskStatus.FAILED
        assert task.validated_findings is None
    asyncio.run(run())
