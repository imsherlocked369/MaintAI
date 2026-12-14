"""Deterministic Supervisor tests; real framework loops, no live model calls."""

import asyncio
from copy import deepcopy
from dataclasses import asdict
import json
from uuid import uuid4

import pytest
import httpx2
from openai import AsyncOpenAI
from agent_framework import Agent

from orchestration import ApprovalStatus, ContractError, SharedMemory, TaskStatus
from orchestration.contracts import make_context
from supervisor_agent import SupervisorAgent, SupervisorLimits
from supervisor_agent.supervisor_agent import _Runtime
from supervisor_agent.supervisor_tools import SupervisorTools
from test_native_diagnostic_agent import ScriptedResponses, tool_fixtures
from test_shared_memory import result_for, PRIVATE

TIME = "2015-12-15 14:00:00"
DIAG = [("investigate_machine_native", {})]
INSPECT = [("inspect_investigation", {})]
MAINT = [("request_maintenance_plan", {})]


def final(code): return [("finalize_investigation", {"outcome_code": code})]
def retry(reason="missing_evidence"): return [("request_additional_diagnosis", {"reason_code": reason})]
def review(revision=1, scope=None):
    return [("request_human_review", {"plan_revision": revision, "action_scope": scope or ["A001"]})]


def diagnostic_result(context, configuration, flags):
    result = result_for(context, configuration)
    if configuration is not None:
        report = result["supervisor_handoff"]["trusted_report"]
        p = report["prediction"]
        p.update(flagged_components=sorted(flags), investigation_recommended=bool(flags))
        for component, values in p["component_results"].items():
            exceeded = component in flags
            values.update(risk_score=0.9 if exceeded else 0.1, threshold_exceeded=exceeded,
                          decision="investigation_recommended" if exceeded else "below_threshold")
        report["assessment"].update(flagged_components=sorted(flags),
            outcome="screening_only" if configuration == "C_sensors_only" else
                    "model_generated_failure_flags" if flags else "no_model_generated_failure_flags")
    return result


class DiagnosticFixture:
    def __init__(self, configuration="A_full", flags=(), failures=None):
        self.configuration, self.flags = configuration, flags
        self.failures, self.calls = list(failures or []), []

    async def investigate(self, **context):
        self.calls.append(deepcopy(context))
        if self.failures:
            value = self.failures.pop(0)
            if isinstance(value, BaseException): raise value
            if value is not None: return deepcopy(value)
        return diagnostic_result(make_context(context["machine_id"], context["simulation_time"], context["source_availability"]),
                                 self.configuration, self.flags)


async def proposal(view):
    """Offline test double only; no production Maintenance Agent is created."""
    findings = view["validated_findings"]
    components = findings["assessment"]["flagged_components"] or ["machine"]
    ref = findings["evidence_index"][0]["evidence_ref"]
    return {"actions": [{"action_id": f"A{i:03d}", "component": c, "action": "inspect",
                          "priority": "high", "evidence_refs": [deepcopy(ref)]}
                         for i, c in enumerate(components, 1)]}


async def execute(turns, *, configuration="A_full", flags=(), failures=None,
                  maintenance=None, limits=None):
    memory = SharedMemory()
    specialist = DiagnosticFixture(configuration, flags, failures)
    provider = ScriptedResponses(turns)
    availability = {"errors": False} if configuration == "B_no_errors" else {
        "errors": False, "maintenance": False, "metadata": False} if configuration == "C_sensors_only" else {
        "telemetry": False} if configuration is None else None
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
        async with AsyncOpenAI(api_key="offline-placeholder", base_url="https://example.invalid/v1",
                               http_client=http, max_retries=0) as sdk:
            supervisor = SupervisorAgent(memory, async_client=sdk, model_id="offline-placeholder",
                diagnostic_factory=lambda: specialist, maintenance_invoker=maintenance, limits=limits)
            result = await supervisor.investigate(11, TIME, source_availability=availability)
            return result, supervisor, provider, specialist


def test_native_supervisor_and_six_bound_schemas():
    async def run():
        memory = SharedMemory(); iid = memory.create_investigation(11, TIME)
        async with AsyncOpenAI(api_key="offline-placeholder") as sdk:
            owner = SupervisorAgent(memory, async_client=sdk, model_id="offline-placeholder")
            runtime = _Runtime(iid, owner.limits); runtime.sdk = sdk; runtime.model_id = "offline-placeholder"
            bound = SupervisorTools(memory, runtime)
            agent = owner._build_agent(bound)
            assert isinstance(agent, Agent)
            tools = agent.default_options["tools"]
            assert {t.name for t in tools} == {"inspect_investigation", "investigate_machine_native",
                "request_additional_diagnosis", "request_maintenance_plan", "request_human_review", "finalize_investigation"}
            for t in tools:
                assert not {"machine_id", "simulation_time", "as_of", "source_availability", "investigation_id", "approved", "approved_by"} & set(t.parameters()["properties"])
    asyncio.run(run())


@pytest.mark.parametrize("turns", [[INSPECT, DIAG, final("monitoring_recommended")],
                                  [DIAG, INSPECT, final("monitoring_recommended")]])
def test_model_selects_different_no_flag_routes(turns):
    result, owner, provider, diagnostic = asyncio.run(execute(turns))
    assert result["status"] == "completed"
    assert result["outcome_code"] == "monitoring_recommended"
    assert [t["tool"] for t in result["execution"]["routing"]] == [x[0][0] for x in turns]
    assert len(provider.requests) == 3
    assert len(diagnostic.calls) == 1
    assert diagnostic.calls[0] == {"machine_id": 11, "simulation_time": TIME,
                                   "source_availability": asdict(owner.memory.get_snapshot(result["state"]["investigation_id"]).context.source_availability)}
    assert all(value is False for key, value in result["safety"].items() if key != "human_approval_required" and key != "decision_support_only")


@pytest.mark.parametrize("flags", [("comp3",), ("comp1", "comp3")])
def test_single_and_multiple_flags_unavailable_production_maintenance(flags):
    result, _, _, _ = asyncio.run(execute([DIAG, MAINT, final("maintenance_planning_unavailable")], flags=flags))
    assert result["outcome_code"] == "maintenance_planning_unavailable"
    assert result["state"]["diagnostic"]["validated_findings"]["assessment"]["flagged_components"] == list(flags)
    assert result["state"]["maintenance"]["proposed_plan"] is None
    assert result["execution"]["specialist_invocations"][-1]["status"] == "unavailable"


@pytest.mark.parametrize("configuration,code", [("B_no_errors", "monitoring_recommended"),
    ("C_sensors_only", "further_evidence_required"), (None, "prediction_blocked")])
def test_degraded_screening_and_blocked_routes(configuration, code):
    result, _, _, _ = asyncio.run(execute([DIAG, final(code)], configuration=configuration))
    assert result["outcome_code"] == code
    assert result["state"]["diagnostic"]["handoff_status"] == "ready"
    assert result["safety"]["machine_safety_established"] is False


def test_additional_diagnosis_uses_fresh_task_and_evidence_namespace():
    result, owner, _, diagnostic = asyncio.run(execute([DIAG, retry(), final("monitoring_recommended")]))
    ids = [e["task_id"] for e in result["execution"]["specialist_invocations"]]
    assert len(ids) == len(set(ids)) == 2
    assert len(diagnostic.calls) == 2 and diagnostic.calls[0] == diagnostic.calls[1]
    findings = result["state"]["diagnostic"]["validated_findings"]
    assert all(e["evidence_ref"]["diagnostic_task_id"] == ids[-1] for e in findings["evidence_index"])
    assert result["execution"]["diagnostic_attempts"] == 2


def test_retry_limit_returns_fixed_rejection_and_preserves_attempt_count():
    result, _, _, diagnostic = asyncio.run(execute([DIAG, retry(), retry(), final("monitoring_recommended")]))
    assert len(diagnostic.calls) == 2
    assert result["execution"]["routing"][2]["code"] == "diagnostic_attempt_limit"
    assert result["outcome_code"] == "monitoring_recommended"


@pytest.mark.parametrize("failed", [RuntimeError(PRIVATE), {}, {"status": "completed", "supervisor_handoff": {"status": "blocked"}}])
def test_failed_or_invalid_diagnostic_can_be_retried(failed):
    result, _, _, diagnostic = asyncio.run(execute([DIAG, retry("specialist_failed"), final("monitoring_recommended")], failures=[failed]))
    assert result["outcome_code"] == "monitoring_recommended"
    assert len(diagnostic.calls) == 2
    assert PRIVATE not in json.dumps(result)


def test_failed_diagnostic_without_retry_has_explicit_failed_outcome():
    result, _, _, _ = asyncio.run(execute([DIAG, final("investigation_failed")], failures=[RuntimeError(PRIVATE)]))
    assert result["outcome_code"] == "investigation_failed"
    assert result["state"]["diagnostic"]["validated_findings"] is None


def test_malformed_maintenance_is_not_a_validated_or_approved_plan():
    async def malformed(view): return {"approved": True, "raw_narrative": PRIVATE}
    result, _, _, _ = asyncio.run(execute([DIAG, MAINT, final("investigation_failed")], flags=("comp3",), maintenance=malformed))
    assert result["outcome_code"] == "investigation_failed"
    assert result["state"]["maintenance"]["proposed_plan"] is None
    assert PRIVATE not in json.dumps(result)


def test_maintenance_retries_are_bounded():
    calls = []
    async def invalid(view): calls.append(view["diagnostic_task_id"]); return {}
    result, _, _, _ = asyncio.run(execute([DIAG, MAINT, MAINT, MAINT, final("investigation_failed")],
                                        flags=("comp3",), maintenance=invalid))
    assert len(calls) == result["execution"]["maintenance_attempts"] == 2
    assert result["execution"]["routing"][3]["code"] == "maintenance_attempt_limit"


def test_screening_is_not_basis_for_irreversible_human_review():
    async def repair(view):
        plan = await proposal(view)
        plan["actions"][0]["action"] = "replace"
        return plan
    result, _, _, _ = asyncio.run(execute([DIAG, MAINT, review(), final("further_evidence_required")],
        configuration="C_sensors_only", flags=("comp3",), maintenance=repair))
    assert result["state"]["human_review"]["status"] == "not_requested"
    assert result["execution"]["routing"][2]["code"] == "insufficient_basis_for_irreversible_plan"


def test_human_request_emits_real_framework_workflow_request():
    result, owner, _, _ = asyncio.run(execute([DIAG, MAINT, review()], flags=("comp3",), maintenance=proposal))
    assert result["status"] == "awaiting_human_review"
    assert result["outcome_code"] == "maintenance_proposal_awaiting_human_review"
    assert result["human_request_id"]
    assert result["state"]["outcome"]["status"] == "open"
    assert result["state"]["maintenance"]["validation_status"] == "not_validated"
    assert result["state"]["human_review"]["status"] == "requested"


@pytest.mark.parametrize("approved,code", [(True, "maintenance_plan_approved"), (False, "maintenance_plan_rejected")])
def test_trusted_human_resume_is_revision_bound(approved, code):
    async def run():
        provider = ScriptedResponses([DIAG, MAINT, review(), final(code)])
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
            async with AsyncOpenAI(api_key="offline-placeholder", http_client=http, max_retries=0) as sdk:
                diagnostic = DiagnosticFixture(flags=("comp3",))
                owner = SupervisorAgent(async_client=sdk, model_id="offline-placeholder",
                    diagnostic_factory=lambda: diagnostic, maintenance_invoker=proposal)
                waiting = await owner.investigate(11, TIME)
                result = await owner.resume(waiting["state"]["investigation_id"],
                    request_id=waiting["human_request_id"], plan_revision=1,
                    action_scope=["A001"], approved=approved, approved_by=str(uuid4()))
                assert result["outcome_code"] == code
                assert result["state"]["human_review"]["status"] == ("approved" if approved else "rejected")
                assert result["state"]["maintenance"]["validation_status"] == "not_validated"
                assert result["safety"]["actions_executed"] is False
                assert result["execution"]["supervisor_model_requests"] == 4
    asyncio.run(run())


def test_stale_review_after_plan_change_is_rejected_without_mutation():
    async def run():
        waiting, owner, _, _ = await execute([DIAG, MAINT, review()], flags=("comp3",), maintenance=proposal)
        iid = waiting["state"]["investigation_id"]
        state = owner.memory.get_snapshot(iid)
        owner.memory.record_maintenance_plan(iid, state.maintenance.task_id, state.maintenance.proposed_plan)
        before = owner.memory.export_snapshot(iid)
        with pytest.raises(ContractError):
            await owner.resume(iid, request_id=waiting["human_request_id"], plan_revision=1,
                               action_scope=["A001"], approved=True, approved_by=str(uuid4()))
        assert owner.memory.export_snapshot(iid) == before
    asyncio.run(run())


@pytest.mark.parametrize("arguments", [{"plan_revision": 1, "action_scope": ["A001"], "approved": True},
                                      {"plan_revision": 0, "action_scope": ["A001"]}])
def test_model_cannot_self_approve_or_review_stale_revision(arguments):
    result, _, _, _ = asyncio.run(execute([DIAG, MAINT,
        [("request_human_review", arguments)], final("further_evidence_required")], flags=("comp3",), maintenance=proposal))
    assert result["state"]["human_review"]["status"] == "not_requested"
    assert result["safety"]["actions_executed"] is False


def test_unknown_self_approval_tool_fails_closed():
    result, _, _, _ = asyncio.run(execute([DIAG, [("record_human_decision", {"approved": True})]]))
    assert result["status"] == "incomplete"
    assert result["state"]["human_review"]["status"] == "not_requested"
    assert result["execution"]["termination_code"] == "unknown_supervisor_tool"


def test_unauthorized_context_arguments_are_rejected_then_safe_routing_continues():
    result, _, _, diagnostic = asyncio.run(execute([
        [("investigate_machine_native", {"machine_id": 999, "simulation_time": "2030-01-01"})],
        DIAG, final("monitoring_recommended")]))
    assert result["outcome_code"] == "monitoring_recommended"
    assert len(diagnostic.calls) == 1 and diagnostic.calls[0]["machine_id"] == 11
    assert result["execution"]["supervisor_tool_invocations"] == 2


def test_supervisor_and_maintenance_views_exclude_private_data_and_subjects():
    seen = []
    async def inspect_proposal(view):
        seen.append(deepcopy(view)); return await proposal(view)
    result, _, provider, _ = asyncio.run(execute([DIAG, INSPECT, MAINT, review()], flags=("comp3",), maintenance=inspect_proposal))
    assert PRIVATE not in json.dumps(result)
    assert PRIVATE not in json.dumps(seen)
    assert PRIVATE not in json.dumps(provider.requests)
    def keys(value):
        if isinstance(value, dict): return set(value) | set().union(*(keys(v) for v in value.values()))
        if isinstance(value, (list, tuple)): return set().union(*(keys(v) for v in value))
        return set()
    for forbidden in ("private_result_ref", "diagnostic_report", "llm_interpretation", "execution_history", "approved_by", "future_failure_labels"):
        assert forbidden not in keys(result["state"])


@pytest.mark.parametrize("limits,turns,termination", [
    (SupervisorLimits(max_model_requests=1), [INSPECT, DIAG], "supervisor_model_budget_exhausted"),
    (SupervisorLimits(max_tool_invocations=1), [[("inspect_investigation", {}), ("investigate_machine_native", {})]], "supervisor_tool_request_budget_exhausted"),
    (SupervisorLimits(), [INSPECT, INSPECT, INSPECT], "non_progressing_actions"),
])
def test_execution_budgets_and_nonprogress(limits, turns, termination):
    result, _, _, _ = asyncio.run(execute(turns, limits=limits))
    assert result["status"] == "incomplete"
    assert result["execution"]["termination_code"] == termination


def test_incomplete_provider_and_narrative_only_are_never_success():
    for turns in [[PRIVATE], [{"id": "resp_incomplete", "object": "response", "status": "incomplete",
                               "output": [], "incomplete_details": {"reason": "max_output_tokens"}}]]:
        result, _, _, _ = asyncio.run(execute(turns))
        assert result["status"] == "incomplete"
        assert result["outcome_code"] == "investigation_incomplete"
        assert PRIVATE not in json.dumps(result["state"])


def test_overall_timeout():
    async def slow(request): await asyncio.sleep(10)
    result, _, _, _ = asyncio.run(execute([slow], limits=SupervisorLimits(timeout_seconds=0.02)))
    assert result["status"] == "incomplete"
    assert result["execution"]["termination_code"] == "investigation_deadline"


def test_cancellation_cleans_only_owned_specialist_task():
    async def run():
        started = asyncio.Event()
        class SlowDiagnostic:
            async def investigate(self, **kwargs):
                started.set()
                await asyncio.Event().wait()
        provider = ScriptedResponses([DIAG])
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
            async with AsyncOpenAI(api_key="offline-placeholder", http_client=http, max_retries=0) as sdk:
                memory = SharedMemory(); iid = memory.create_investigation(11, TIME)
                owner = SupervisorAgent(memory, async_client=sdk, model_id="offline-placeholder", diagnostic_factory=SlowDiagnostic)
                pending = asyncio.create_task(owner.run(iid))
                await started.wait(); pending.cancel()
                with pytest.raises(asyncio.CancelledError): await pending
                state = memory.get_snapshot(iid)
                assert state.diagnostic.task_status == TaskStatus.FAILED
                assert state.outcome.code == "cancelled"
                assert state.diagnostic.validated_findings is None
    asyncio.run(run())


def test_cancel_suppressing_maintenance_cannot_publish_late_proposal():
    async def run():
        started = asyncio.Event()
        async def late(view):
            started.set()
            try: await asyncio.Event().wait()
            except asyncio.CancelledError: return await proposal(view)
        provider = ScriptedResponses([DIAG, MAINT])
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
            async with AsyncOpenAI(api_key="offline-placeholder", http_client=http, max_retries=0) as sdk:
                diagnostic = DiagnosticFixture(flags=("comp3",))
                owner = SupervisorAgent(async_client=sdk, model_id="offline-placeholder",
                    diagnostic_factory=lambda: diagnostic, maintenance_invoker=late)
                pending = asyncio.create_task(owner.investigate(11, TIME))
                await started.wait(); pending.cancel()
                with pytest.raises(asyncio.CancelledError): await pending
                state = owner.memory.get_snapshot(next(iter(owner._runs)))
                assert state.maintenance.proposed_plan is None
                assert state.maintenance.task_status == TaskStatus.FAILED
    asyncio.run(run())


def test_superseded_diagnostic_cannot_modify_new_task():
    async def run():
        memory = SharedMemory(); iid = memory.create_investigation(11, TIME)
        class Superseded:
            async def investigate(self, **context):
                old = memory.get_snapshot(iid).diagnostic.task_id
                memory.record_diagnostic_failure(iid, old, RuntimeError())
                memory.start_diagnostic_task(iid)
                return diagnostic_result(memory.get_snapshot(iid).context, "A_full", ())
        provider = ScriptedResponses([DIAG, "Cannot obtain a current result."])
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
            async with AsyncOpenAI(api_key="offline-placeholder", http_client=http, max_retries=0) as sdk:
                owner = SupervisorAgent(memory, async_client=sdk, model_id="offline-placeholder", diagnostic_factory=Superseded)
                result = await owner.run(iid)
                assert result["status"] == "incomplete"
                state = memory.get_snapshot(iid)
                assert state.diagnostic.task_status == TaskStatus.RUNNING
                assert state.diagnostic.validated_findings is None
    asyncio.run(run())


def test_superseded_maintenance_cannot_modify_new_diagnosis():
    async def run():
        memory = SharedMemory(); iid = memory.create_investigation(11, TIME)
        async def stale(view):
            plan = await proposal(view)
            memory.start_diagnostic_task(iid)
            return plan
        provider = ScriptedResponses([DIAG, MAINT, "Current diagnosis changed."])
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
            async with AsyncOpenAI(api_key="offline-placeholder", http_client=http, max_retries=0) as sdk:
                owner = SupervisorAgent(memory, async_client=sdk, model_id="offline-placeholder",
                    diagnostic_factory=DiagnosticFixture, maintenance_invoker=stale)
                result = await owner.run(iid)
                assert result["state"]["maintenance"]["proposed_plan"] is None
                assert memory.get_snapshot(iid).diagnostic.task_status == TaskStatus.RUNNING
    asyncio.run(run())


def test_flagged_prediction_cannot_be_finalized_as_no_flag_monitoring():
    result, _, _, _ = asyncio.run(execute([DIAG, final("monitoring_recommended"), "Incomplete."], flags=("comp3",)))
    assert result["status"] == "incomplete"
    assert result["outcome_code"] != "monitoring_recommended"
    assert result["execution"]["routing"][1]["status"] == "rejected"


def test_investigations_have_independent_sessions_and_context():
    async def run():
        provider = ScriptedResponses([DIAG, final("monitoring_recommended"), DIAG, final("monitoring_recommended")])
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
            async with AsyncOpenAI(api_key="offline-placeholder", http_client=http, max_retries=0) as sdk:
                fixture = DiagnosticFixture()
                owner = SupervisorAgent(async_client=sdk, model_id="offline-placeholder", diagnostic_factory=lambda: fixture)
                a = await owner.investigate(11, TIME)
                b = await owner.investigate(12, TIME)
                first, second = a["state"]["investigation_id"], b["state"]["investigation_id"]
                assert first != second
                assert owner._runs[first].session is not owner._runs[second].session
                assert a["state"]["context"]["machine_id"] == 11 and b["state"]["context"]["machine_id"] == 12
    asyncio.run(run())


def test_real_native_diagnostic_nested_framework_execution(tool_fixtures):
    async def run():
        provider = ScriptedResponses([DIAG, [("validate_sensor_data", {})],
            [("predict_failure", {"configuration": "A_full"})], PRIVATE,
            MAINT, final("maintenance_planning_unavailable")])
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(provider)) as http:
            async with AsyncOpenAI(api_key="offline-placeholder", http_client=http, max_retries=0) as sdk:
                owner = SupervisorAgent(async_client=sdk, model_id="offline-placeholder")
                result = await owner.investigate(11, TIME)
                assert result["outcome_code"] == "maintenance_planning_unavailable"
                assert len(provider.requests) == 6
                assert result["execution"]["supervisor_model_requests"] == 3
                diagnostic = result["execution"]["specialist_invocations"][0]
                assert diagnostic["model_requests"] == 3 and diagnostic["tool_calls"] == 2
                assert PRIVATE not in json.dumps(provider.requests[-1])
    asyncio.run(run())


@pytest.mark.parametrize("values", [{"max_model_requests": True}, {"max_tool_invocations": 0},
    {"timeout_seconds": float("inf")}, {"max_diagnostic_attempts": -1}])
def test_invalid_limits(values):
    with pytest.raises(ValueError): SupervisorLimits(**values)
