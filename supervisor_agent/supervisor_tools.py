"""Bound tools, filtered views and framework human-review requests.

SharedMemory is the only investigation store. This module owns no duplicate
findings or plans, and never forwards raw specialist envelopes to the Supervisor.
"""

import asyncio
from dataclasses import asdict, dataclass
import json
import time
from typing import Literal
from pydantic import BaseModel, ConfigDict

from agent_framework import Executor, WorkflowBuilder, WorkflowContext, handler, response_handler, tool

from orchestration import Actor, ApprovalStatus, ContractError, SharedMemory, TaskStatus
from orchestration.contracts import require
from orchestration.native_diagnostic import build_native_diagnostic_tool
from orchestration.state import PayloadReference


class SupervisorStopped(RuntimeError):
    """Fixed application control code, never provider/agent exception text."""


class MaintenanceUnavailable(RuntimeError):
    pass


class _StrictArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _NoArguments(_StrictArguments):
    pass


class _AdditionalArguments(_StrictArguments):
    reason_code: Literal["missing_evidence", "conflicting_evidence", "specialist_failed"]


class _ReviewArguments(_StrictArguments):
    plan_revision: int
    action_scope: list[str]


class _FinalizeArguments(_StrictArguments):
    outcome_code: Literal["monitoring_recommended", "further_evidence_required", "maintenance_planning_unavailable",
                          "prediction_blocked", "investigation_incomplete", "investigation_failed",
                          "maintenance_plan_approved", "maintenance_plan_rejected"]


def filtered_view(memory: SharedMemory, investigation_id: str, maintenance_available: bool) -> dict:
    s = memory.get_snapshot(investigation_id)
    diagnostic = {k: getattr(s.diagnostic, k) for k in
                  ("task_id", "task_status", "result_status", "handoff_status", "validated_findings")}
    diagnostic["validation_summary"] = asdict(s.diagnostic.validation_summary) if s.diagnostic.validation_summary else None
    maintenance = {k: getattr(s.maintenance, k) for k in
                   ("task_id", "task_status", "result_status", "plan_revision", "proposed_plan", "validation_status")}
    approval = {k: getattr(s.human_approval, k) for k in (
        "approval_id", "status", "requested_plan_revision", "requested_action_scope",
        "approved_plan_revision", "approved_action_scope")}
    return {"schema_version": s.schema_version, "investigation_id": s.investigation_id,
            "context": asdict(s.context), "revision": s.revision,
            "diagnostic": diagnostic, "maintenance": maintenance,
            "maintenance_implementation_available": maintenance_available,
            "human_review": approval, "supervisor": asdict(s.supervisor),
            "events": [asdict(e) for e in s.events], "outcome": asdict(s.outcome),
            "operational_restrictions": asdict(s.operational_restrictions)}


def outcome_from_state(memory, iid):
    s = memory.get_snapshot(iid)
    if s.outcome.status == "open" and s.human_approval.status == ApprovalStatus.REQUESTED:
        return "maintenance_proposal_awaiting_human_review"
    code = s.outcome.code
    if code == "no_action": return "monitoring_recommended"
    if code in ("plan_approved", "plan_rejected"): return "maintenance_" + code
    if code == "review_required": return "further_evidence_required"
    if code == "blocked":
        f = s.diagnostic.validated_findings
        if f and not f["data_quality"]["prediction_allowed"]: return "prediction_blocked"
        if s.maintenance.error and s.maintenance.error.exception_type == "MaintenanceUnavailable":
            return "maintenance_planning_unavailable"
        if s.diagnostic.task_status == TaskStatus.FAILED or s.maintenance.task_status == TaskStatus.FAILED:
            return "investigation_failed"
    return "investigation_incomplete"


@dataclass(frozen=True)
class HumanReviewRequest:
    investigation_id: str
    approval_id: str
    plan_revision: int
    action_scope: tuple[str, ...]


@dataclass(frozen=True)
class HumanReviewDecision:
    plan_revision: int
    action_scope: tuple[str, ...]
    approved: bool
    approved_by: str


class HumanReviewExecutor(Executor):
    """Only a trusted host supplies workflow responses; role strings are not auth."""
    def __init__(self, memory):
        super().__init__(id="maintai_human_review")
        self.memory = memory

    @handler
    async def request(self, request: HumanReviewRequest, ctx: WorkflowContext) -> None:
        await ctx.request_info(request_data=request, response_type=HumanReviewDecision)

    @response_handler
    async def decide(self, original_request: HumanReviewRequest, response: HumanReviewDecision,
                     ctx: WorkflowContext) -> None:
        approval = self.memory.get_snapshot(original_request.investigation_id).human_approval
        require(approval.approval_id == original_request.approval_id, "stale_human_request")
        require(response.plan_revision == original_request.plan_revision
                and tuple(sorted(response.action_scope)) == original_request.action_scope,
                "human_request_scope_mismatch")
        self.memory.record_human_decision(original_request.investigation_id,
            response.plan_revision, response.action_scope, response.approved, response.approved_by)
        await ctx.yield_output({"human_decision_recorded": True})


async def pause_for_review(memory, run):
    s = memory.get_snapshot(run.investigation_id)
    a = s.human_approval
    request = HumanReviewRequest(s.investigation_id, a.approval_id,
                                 a.requested_plan_revision, a.requested_action_scope)
    run.review_workflow = WorkflowBuilder(start_executor=HumanReviewExecutor(memory)).build()
    result = await run.review_workflow.run(request)
    events = result.get_request_info_events()
    require(len(events) == 1, "human_workflow_request_missing")
    run.review_request_id = events[0].request_id


def token_usage(value):
    value = value if isinstance(value, dict) else {}
    return {key: value.get(key) if type(value.get(key)) is int and value[key] >= 0 else None
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")}


class SupervisorTools:
    def __init__(self, memory, run, diagnostic_factory=None, maintenance_invoker=None):
        self.memory, self.run = memory, run
        self.diagnostic_factory = diagnostic_factory
        self.maintenance_invoker = maintenance_invoker

    def view(self):
        return filtered_view(self.memory, self.run.investigation_id, self.maintenance_invoker is not None)

    def check(self):
        r = self.run
        if asyncio.current_task().cancelling():
            raise asyncio.CancelledError
        if not r.active or time.monotonic() >= r.deadline:
            r.stop_code = "investigation_deadline"
            raise SupervisorStopped(r.stop_code)
        s = self.memory.get_snapshot(r.investigation_id)
        if s.outcome.status != "open": raise SupervisorStopped("state_finalized")
        if s.human_approval.status == ApprovalStatus.REQUESTED: raise SupervisorStopped("awaiting_human_review")
        return s

    async def call(self, name, operation):
        r = self.run
        async with r.tool_lock:
            self.check()
            if r.tools >= r.limits.max_tool_invocations:
                r.stop_code = "supervisor_tool_budget_exhausted"
                raise SupervisorStopped(r.stop_code)
            r.tools += 1
            trace = {"tool": name, "status": "running", "revision_before": self.view()["revision"]}
            r.routing.append(trace)
            s = self.memory.get_snapshot(r.investigation_id)
            signature = (s.diagnostic.task_id, s.diagnostic.task_status, s.maintenance.task_id,
                         s.maintenance.task_status, s.maintenance.plan_revision, s.human_approval.status)
            fingerprint = (name, signature)
            r.repeated = r.repeated + 1 if r.last_action == fingerprint else 0
            r.last_action = fingerprint
            if r.repeated >= 2:
                r.stop_code = "non_progressing_actions"
                trace.update(status="rejected", code=r.stop_code)
                raise SupervisorStopped(r.stop_code)
            try:
                value = await operation()
                trace.update(status="returned", revision_after=self.view()["revision"])
                return json.dumps(value, allow_nan=False)
            except asyncio.CancelledError:
                trace.update(status="cancelled")
                raise
            except (ContractError, SupervisorStopped) as error:
                trace.update(status="rejected", code=str(error))
                return json.dumps({"status": "blocked", "code": str(error)})
            except Exception:
                trace.update(status="failed", code="supervisor_tool_failed")
                return json.dumps({"status": "blocked", "code": "supervisor_tool_failed"})

    async def diagnosis(self, additional=False, reason="missing_evidence"):
        r, memory, iid = self.run, self.memory, self.run.investigation_id
        s = self.check()
        require(r.diagnostic_attempts < r.limits.max_diagnostic_attempts, "diagnostic_attempt_limit")
        require((s.diagnostic.task_id is not None) == additional, "use_additional_diagnosis_for_retry")
        r.diagnostic_attempts += 1
        memory.record_supervisor_decision(iid, "request_more_data" if additional else "delegate_diagnostic",
            "task_failed" if reason == "specialist_failed" else "retry" if additional else "initial_assessment")
        owner = self

        class TrackedDiagnostic:
            async def investigate(self, **context):
                entry = {"agent": "diagnostic", "task_id": memory.get_snapshot(iid).diagnostic.task_id,
                         "status": "running", "model_requests": None, "tool_calls": None}
                r.specialists.append(entry)
                try:
                    if owner.diagnostic_factory is None:
                        from diagnostic_agent.agents.framework_agent import FrameworkDiagnosticAgent
                        agent = FrameworkDiagnosticAgent(async_client=r.sdk, model_id=r.model_id,
                            timeout_seconds=min(180.0, max(0.001, r.deadline - time.monotonic())))
                    else:
                        agent = owner.diagnostic_factory()
                    result = await agent.investigate(**context)
                    entry["status"] = result.get("status") if result.get("status") in ("completed", "limited", "incomplete", "error") else "invalid"
                    metrics = result.get("metrics") or {}
                    for target, source in (("model_requests", "llm_requests"), ("tool_calls", "tool_calls_used")):
                        value = metrics.get(source)
                        entry[target] = value if type(value) is int and value >= 0 else None
                    elapsed = metrics.get("execution_time_seconds")
                    entry["execution_time_seconds"] = elapsed if type(elapsed) in (int, float) and 0 <= elapsed < float("inf") else None
                    entry["token_usage"] = token_usage(metrics.get("token_usage"))
                    return result
                except asyncio.CancelledError:
                    entry["status"] = "cancelled"
                    raise
                except Exception:
                    entry["status"] = "failed"
                    raise

        adapter = build_native_diagnostic_tool(memory, iid, diagnostic_factory=TrackedDiagnostic,
            timeout_seconds=min(190.0, max(0.001, r.deadline - time.monotonic())))
        result = await adapter.invoke(arguments={}, skip_parsing=True)
        self.check()
        return json.loads(result)

    async def maintenance(self):
        r, memory, iid = self.run, self.memory, self.run.investigation_id
        self.check()
        require(r.maintenance_attempts < r.limits.max_maintenance_attempts, "maintenance_attempt_limit")
        view = memory.maintenance_input(iid)
        memory.record_supervisor_decision(iid, "delegate_maintenance", "flagged_component")
        task = memory.start_maintenance_task(iid)
        r.maintenance_attempts += 1
        entry = {"agent": "maintenance", "task_id": task, "status": "running", "model_requests": None}
        r.specialists.append(entry)
        try:
            if self.maintenance_invoker is None:
                entry.update(status="unavailable", model_requests=0)
                raise MaintenanceUnavailable()
            proposal = await asyncio.wait_for(self.maintenance_invoker(view),
                timeout=min(190.0, max(0.001, r.deadline - time.monotonic())))
            self.check()
            memory.record_maintenance_plan(iid, task, proposal)
            entry["status"] = "proposed"
        except BaseException as error:
            current = memory.get_snapshot(iid).maintenance
            if current.task_id == task and current.task_status == TaskStatus.RUNNING:
                memory.record_maintenance_failure(iid, task, error)
            if isinstance(error, asyncio.CancelledError):
                entry["status"] = "cancelled"
                raise
            if not isinstance(error, MaintenanceUnavailable): entry["status"] = "failed"
        return {"status": entry["status"], "maintenance": self.view()["maintenance"]}

    def build(self):
        @tool(schema=_NoArguments)
        async def inspect_investigation() -> str:
            """Inspect filtered authoritative investigation facts, task and approval status."""
            async def action():
                self.memory.record_event(self.run.investigation_id, Actor.SYSTEM, Actor.SUPERVISOR,
                    "result_received", payload_refs=(PayloadReference("context", self.run.investigation_id),))
                return self.view()
            return await self.call("inspect_investigation", action)

        @tool(schema=_NoArguments)
        async def investigate_machine_native() -> str:
            """Delegate the initial diagnosis to the native framework Diagnostic Agent."""
            return await self.call("investigate_machine_native", self.diagnosis)

        @tool(schema=_AdditionalArguments)
        async def request_additional_diagnosis(reason_code: Literal["missing_evidence", "conflicting_evidence", "specialist_failed"]) -> str:
            """Retry a whole-context diagnosis; focused evidence requests are unsupported."""
            return await self.call("request_additional_diagnosis", lambda: self.diagnosis(True, reason_code))

        @tool(schema=_NoArguments)
        async def request_maintenance_plan() -> str:
            """Request a structurally checked proposal from the actual injected specialist."""
            return await self.call("request_maintenance_plan", self.maintenance)

        @tool(schema=_ReviewArguments)
        async def request_human_review(plan_revision: int, action_scope: list[str]) -> str:
            """Pause for external human review of this exact plan revision/action scope."""
            async def action():
                s = self.check()
                require(s.maintenance.proposed_plan is not None, "maintenance_plan_missing")
                f = s.diagnostic.validated_findings
                scope = self.memory._plan_scope(s, plan_revision, action_scope)
                actions = [a for a in s.maintenance.proposed_plan["actions"] if a["action_id"] in scope]
                if f["prediction"].get("screening_only") or not f["data_quality"]["prediction_allowed"]:
                    require(not any(a["action"] in ("repair", "replace") for a in actions), "insufficient_basis_for_irreversible_plan")
                self.memory.request_human_approval(self.run.investigation_id, plan_revision, action_scope)
                self.memory.record_supervisor_decision(self.run.investigation_id, "request_human_review", "human_review")
                return {"status": "awaiting_human_review", "human_review": self.view()["human_review"]}
            return await self.call("request_human_review", action)

        @tool(schema=_FinalizeArguments)
        async def finalize_investigation(outcome_code: Literal[
            "monitoring_recommended", "further_evidence_required", "maintenance_planning_unavailable",
            "prediction_blocked", "investigation_incomplete", "investigation_failed",
            "maintenance_plan_approved", "maintenance_plan_rejected"]) -> str:
            """Select a structured outcome; application checks state and human authority."""
            async def action():
                s = self.check()
                require(s.diagnostic.task_id is not None, "diagnosis_required")
                if outcome_code == "maintenance_planning_unavailable":
                    require(s.maintenance.error is not None and s.maintenance.error.exception_type == "MaintenanceUnavailable", "maintenance_not_unavailable")
                if outcome_code == "prediction_blocked":
                    require(s.diagnostic.validated_findings is not None and not s.diagnostic.validated_findings["data_quality"]["prediction_allowed"], "prediction_not_blocked")
                if outcome_code == "further_evidence_required": require(s.diagnostic.validated_findings is not None, "validated_findings_required")
                if outcome_code == "investigation_failed":
                    require(s.diagnostic.task_status == TaskStatus.FAILED or s.maintenance.task_status == TaskStatus.FAILED, "specialist_failure_required")
                codes = {"monitoring_recommended": "no_action", "further_evidence_required": "review_required",
                         "maintenance_plan_approved": "plan_approved", "maintenance_plan_rejected": "plan_rejected"}
                self.memory.record_supervisor_decision(self.run.investigation_id, "close", "complete")
                self.memory.finalize_investigation(self.run.investigation_id, codes.get(outcome_code, "blocked"))
                return {"outcome_code": outcome_from_state(self.memory, self.run.investigation_id), "state": self.view()}
            return await self.call("finalize_investigation", action)

        return [inspect_investigation, investigate_machine_native, request_additional_diagnosis,
                request_maintenance_plan, request_human_review, finalize_investigation]
