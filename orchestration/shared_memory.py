"""In-process state service for trusted application code, not an agent tool.

No disk persistence, network calls, agent execution, or physical actions. Every
mutation is copy/validate/commit under one lock; rejected operations are atomic.
"""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import re
from threading import RLock
from typing import Any, TypeVar
from uuid import uuid4

from .contracts import (
    ContractError, choice, integer, make_context, project_diagnostic, project_plan,
    require, uuid_string,
)
from .state import (
    Actor, ApprovalStatus, CommunicationEvent, Delegation, DiagnosticTask,
    ErrorSummary, HumanApproval, InvestigationState, MaintenanceTask,
    PayloadReference, SupervisorDecision, TaskStatus,
)

T = TypeVar("T")
DECISIONS = ("delegate_diagnostic", "delegate_maintenance", "request_more_data", "request_human_review", "hold", "close")
REASONS = ("initial_assessment", "flagged_component", "data_quality", "screening_only", "prediction_blocked", "human_review", "retry", "task_failed", "complete")
OUTCOMES = ("review_required", "plan_approved", "plan_rejected", "no_action", "blocked", "cancelled")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _id() -> str:
    return str(uuid4())


class SharedMemory:
    """Only a trusted controller may call mutation methods.

    Actor labels are trace metadata, never authentication. In particular,
    record_human_decision requires the application to authenticate the human
    out of band and pass their opaque UUID subject ID. Never expose it to LLMs.
    """

    def __init__(self) -> None:
        self._states: dict[str, InvestigationState] = {}
        self._lock = RLock()

    def create_investigation(self, machine_id: int, simulation_time: str | datetime,
                             source_availability: Mapping[str, bool] | None = None) -> str:
        context = make_context(machine_id, simulation_time, source_availability)
        with self._lock:
            investigation_id = _id()
            state = InvestigationState("1.0", investigation_id, context, _now())
            self._emit(state, "investigation_created", Actor.SYSTEM, Actor.SUPERVISOR)
            self._states[investigation_id] = state
            return investigation_id

    def get_snapshot(self, investigation_id: str) -> InvestigationState:
        """A defensive application snapshot, not an unrestricted agent input."""
        with self._lock:
            return deepcopy(self._get(investigation_id))

    def export_snapshot(self, investigation_id: str) -> dict[str, Any]:
        """JSON primitives only. Persistence is deliberately left to the caller."""
        return json.loads(json.dumps(asdict(self.get_snapshot(investigation_id)), allow_nan=False))

    def _get(self, investigation_id: str) -> InvestigationState:
        if investigation_id not in self._states:
            raise KeyError("investigation_not_found")
        return self._states[investigation_id]

    def _mutate(self, investigation_id: str, operation: Callable[[InvestigationState], T]) -> T:
        with self._lock:
            current = self._get(investigation_id)
            require(current.outcome.status == "open", "investigation_finalized")
            candidate = deepcopy(current)
            candidate.revision += 1
            result = operation(candidate)
            # Ensure no non-finite/non-JSON value can enter an accepted snapshot.
            json.dumps(asdict(candidate), allow_nan=False)
            self._states[investigation_id] = candidate
            return deepcopy(result)

    @staticmethod
    def _emit(state: InvestigationState, event_type: str, sender: Actor, recipient: Actor,
              task_id: str | None = None, refs: tuple[PayloadReference, ...] = ()) -> str:
        event = CommunicationEvent(_id(), state.investigation_id, _now(), sender, recipient,
                                   task_id, event_type, refs, state.revision)
        state.events.append(event)
        return event.event_id

    def _invalidate_approval(self, state: InvestigationState) -> None:
        if state.human_approval.status != ApprovalStatus.NOT_REQUESTED:
            state.human_approval = HumanApproval(status=ApprovalStatus.INVALIDATED)
            self._emit(state, "approval_invalidated", Actor.SYSTEM, Actor.SUPERVISOR)

    @staticmethod
    def _task(state: InvestigationState, agent: str, task_id: str,
              statuses: tuple[TaskStatus, ...] = (TaskStatus.RUNNING,)) -> Any:
        task = getattr(state, agent)
        require(task.task_id == task_id and task_id is not None, "stale_task")
        require(task.task_status in statuses, "invalid_task_transition")
        return task

    @staticmethod
    def _ready(state: InvestigationState) -> None:
        require(state.diagnostic.task_status == TaskStatus.FINISHED
                and state.diagnostic.result_status == "completed"
                and state.diagnostic.handoff_status == "ready"
                and state.diagnostic.validated_findings is not None, "diagnostic_not_ready")

    def start_diagnostic_task(self, investigation_id: str) -> str:
        def operation(state):
            require(state.diagnostic.task_status != TaskStatus.RUNNING, "diagnostic_already_running")
            self._invalidate_approval(state)
            if state.maintenance.task_id:
                self._emit(state, "maintenance_invalidated", Actor.SYSTEM, Actor.SUPERVISOR,
                           state.maintenance.task_id)
            # Revision counters survive retries, including a new diagnosis.
            state.maintenance = MaintenanceTask(plan_revision=state.maintenance.plan_revision)
            task_id = _id()
            state.diagnostic = DiagnosticTask(task_id=task_id, task_status=TaskStatus.RUNNING)
            state.supervisor.delegations.append(Delegation(task_id, Actor.DIAGNOSTIC, _now()))
            self._emit(state, "diagnostic_started", Actor.SUPERVISOR, Actor.DIAGNOSTIC, task_id)
            return task_id
        return self._mutate(investigation_id, operation)

    def record_diagnostic_result(self, investigation_id: str, task_id: str, result: dict[str, Any],
                                 private_result_ref: str | None = None) -> None:
        def operation(state):
            task = self._task(state, "diagnostic", task_id)
            ref = uuid_string(private_result_ref) if private_result_ref is not None else None
            try:
                findings, validation = project_diagnostic(result, state.context, investigation_id, task_id)
            except (TypeError, KeyError, OverflowError):
                raise ContractError("malformed_handoff") from None
            self._invalidate_approval(state)
            task.task_status = TaskStatus.FINISHED
            task.result_status = "completed"
            task.handoff_status = "ready"
            task.validation_summary = validation
            task.validated_findings = findings
            task.private_result_ref = ref
            self._emit(state, "diagnostic_accepted", Actor.DIAGNOSTIC, Actor.SUPERVISOR, task_id,
                       (PayloadReference("diagnostic_findings", task_id, state.revision),))
        self._mutate(investigation_id, operation)

    def record_diagnostic_failure(self, investigation_id: str, task_id: str, error: BaseException,
                                  result_status: str | None = None) -> None:
        def operation(state):
            task = self._task(state, "diagnostic", task_id)
            require(isinstance(error, BaseException), "invalid_error")
            native = choice(result_status, ("completed","limited","incomplete","error")) if result_status is not None else None
            task.task_status = TaskStatus.FAILED
            task.result_status = native
            task.handoff_status = "blocked"
            task.error = self._error("diagnostic_failed", error)
            self._emit(state, "diagnostic_failed", Actor.DIAGNOSTIC, Actor.SUPERVISOR, task_id)
        self._mutate(investigation_id, operation)

    @staticmethod
    def _error(code: str, error: BaseException) -> ErrorSummary:
        name = type(error).__name__
        return ErrorSummary(code, name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", name) else "Exception")

    def maintenance_input(self, investigation_id: str) -> dict[str, Any]:
        """Curated facts and references only; no private reference/errors/check logs."""
        with self._lock:
            state = self._get(investigation_id)
            require(state.outcome.status == "open", "investigation_finalized")
            self._ready(state)
            return deepcopy({"schema_version":state.schema_version, "investigation_id":investigation_id,
                             "diagnostic_task_id":state.diagnostic.task_id, "revision":state.revision,
                             "context":asdict(state.context), "validated_findings":state.diagnostic.validated_findings})

    def start_maintenance_task(self, investigation_id: str) -> str:
        def operation(state):
            self._ready(state)
            require(state.maintenance.task_status != TaskStatus.RUNNING, "maintenance_already_running")
            self._invalidate_approval(state)
            task_id = _id()
            state.maintenance = MaintenanceTask(task_id=task_id, diagnostic_task_id=state.diagnostic.task_id,
                                               task_status=TaskStatus.RUNNING, plan_revision=state.maintenance.plan_revision)
            state.supervisor.delegations.append(Delegation(task_id, Actor.MAINTENANCE, _now(), state.diagnostic.task_id))
            self._emit(state, "maintenance_started", Actor.SUPERVISOR, Actor.MAINTENANCE, task_id)
            return task_id
        return self._mutate(investigation_id, operation)

    def record_maintenance_plan(self, investigation_id: str, task_id: str, plan: dict[str, Any]) -> int:
        def operation(state):
            self._ready(state)
            task = self._task(state, "maintenance", task_id, (TaskStatus.RUNNING, TaskStatus.FINISHED))
            require(task.diagnostic_task_id == state.diagnostic.task_id, "stale_task")
            try:
                projected = project_plan(plan, state.diagnostic.validated_findings, investigation_id, state.diagnostic.task_id)
            except (TypeError, KeyError, OverflowError):
                raise ContractError("malformed_maintenance_plan") from None
            self._invalidate_approval(state)
            task.proposed_plan = projected
            task.plan_revision += 1
            task.task_status = TaskStatus.FINISHED
            task.result_status = "proposed"
            task.validation_status = "not_validated"
            self._emit(state, "maintenance_plan_recorded", Actor.MAINTENANCE, Actor.SUPERVISOR, task_id,
                       (PayloadReference("maintenance_plan", task_id, task.plan_revision),))
            return task.plan_revision
        return self._mutate(investigation_id, operation)

    def record_maintenance_failure(self, investigation_id: str, task_id: str, error: BaseException) -> None:
        def operation(state):
            task = self._task(state, "maintenance", task_id)
            require(isinstance(error, BaseException), "invalid_error")
            task.task_status = TaskStatus.FAILED
            task.result_status = "error"
            task.error = self._error("maintenance_failed", error)
            self._emit(state, "maintenance_failed", Actor.MAINTENANCE, Actor.SUPERVISOR, task_id)
        self._mutate(investigation_id, operation)

    def record_supervisor_decision(self, investigation_id: str, decision: str, reason_code: str,
                                   task_id: str | None = None) -> str:
        def operation(state):
            choice(decision, DECISIONS); choice(reason_code, REASONS)
            self._known_task(state, task_id)
            value = SupervisorDecision(_id(), _now(), decision, reason_code, task_id)
            state.supervisor.decisions.append(value)
            self._emit(state, "decision_recorded", Actor.SUPERVISOR, Actor.SYSTEM, task_id,
                       (PayloadReference("supervisor_decision", value.decision_id, state.revision),))
            return value.decision_id
        return self._mutate(investigation_id, operation)

    @staticmethod
    def _known_task(state: InvestigationState, task_id: str | None) -> None:
        if task_id is not None:
            require(task_id in {d.task_id for d in state.supervisor.delegations}, "unknown_task")

    def record_event(self, investigation_id: str, sender: Actor | str, recipient: Actor | str,
                     event_type: str, task_id: str | None = None,
                     payload_refs: Sequence[PayloadReference] = ()) -> str:
        def operation(state):
            choice(event_type, ("handoff_sent", "result_received", "review_requested"))
            try:source, target = Actor(sender), Actor(recipient)
            except (ValueError, TypeError):raise ContractError("unknown_actor") from None
            self._known_task(state, task_id)
            known = {state.investigation_id} | {d.task_id for d in state.supervisor.delegations} | {d.decision_id for d in state.supervisor.decisions}
            if state.human_approval.approval_id:known.add(state.human_approval.approval_id)
            refs = []
            for ref in payload_refs:
                require(isinstance(ref, PayloadReference), "invalid_payload_reference")
                choice(ref.kind, ("context","diagnostic_findings","maintenance_plan","supervisor_decision","approval","outcome"))
                uuid_string(ref.reference_id)
                require(ref.reference_id in known, "unknown_payload_reference")
                if ref.revision is not None:require(integer(ref.revision) <= state.revision, "future_revision")
                refs.append(ref)
            return self._emit(state, event_type, source, target, task_id, tuple(refs))
        return self._mutate(investigation_id, operation)

    @staticmethod
    def _plan_scope(state: InvestigationState, plan_revision: int, action_scope: Sequence[str]) -> tuple[str, ...]:
        require(state.maintenance.task_status == TaskStatus.FINISHED
                and state.maintenance.proposed_plan is not None, "maintenance_plan_missing")
        require(integer(plan_revision, 1) == state.maintenance.plan_revision, "stale_plan_revision")
        require(isinstance(action_scope, (list, tuple)) and bool(action_scope), "invalid_action_scope")
        require(all(type(s) is str for s in action_scope), "invalid_action_scope")
        require(len(action_scope) == len(set(action_scope)), "invalid_action_scope")
        known = {a["action_id"] for a in state.maintenance.proposed_plan["actions"]}
        require(set(action_scope) <= known, "invalid_action_scope")
        return tuple(sorted(action_scope))

    def request_human_approval(self, investigation_id: str, plan_revision: int,
                               action_scope: Sequence[str]) -> None:
        def operation(state):
            self._ready(state)
            scope = self._plan_scope(state, plan_revision, action_scope)
            require(state.human_approval.status != ApprovalStatus.REQUESTED, "approval_already_requested")
            state.human_approval = HumanApproval(approval_id=_id(), status=ApprovalStatus.REQUESTED,
                                                 requested_plan_revision=plan_revision, requested_action_scope=scope)
            self._emit(state, "approval_requested", Actor.SUPERVISOR, Actor.HUMAN, state.maintenance.task_id,
                       (PayloadReference("approval", state.human_approval.approval_id, plan_revision),))
        self._mutate(investigation_id, operation)

    def record_human_decision(self, investigation_id: str, plan_revision: int, action_scope: Sequence[str],
                              approved: bool, approved_by: str) -> None:
        """Record an externally authenticated decision; a UUID/role is not proof of identity."""
        def operation(state):
            self._ready(state)
            require(type(approved) is bool, "invalid_human_decision")
            reviewer = uuid_string(approved_by)
            scope = self._plan_scope(state, plan_revision, action_scope)
            approval = state.human_approval
            require(approval.status == ApprovalStatus.REQUESTED, "approval_not_requested")
            require(approval.requested_plan_revision == plan_revision
                    and approval.requested_action_scope == scope, "approval_scope_mismatch")
            approval.status = ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
            approval.reviewed_by, approval.reviewed_at = reviewer, _now()
            if approved:
                approval.approved_plan_revision = plan_revision
                approval.approved_action_scope = scope
                approval.approved_by, approval.approved_at = reviewer, approval.reviewed_at
            self._emit(state, "approval_approved" if approved else "approval_rejected", Actor.HUMAN,
                       Actor.SUPERVISOR, state.maintenance.task_id,
                       (PayloadReference("approval", approval.approval_id, plan_revision),))
        self._mutate(investigation_id, operation)

    def finalize_investigation(self, investigation_id: str, outcome_code: str) -> None:
        def operation(state):
            choice(outcome_code, OUTCOMES)
            require(state.diagnostic.task_status != TaskStatus.RUNNING
                    and state.maintenance.task_status != TaskStatus.RUNNING, "task_still_running")
            if outcome_code == "plan_approved":
                approval = state.human_approval
                require(approval.status == ApprovalStatus.APPROVED, "human_approval_missing")
                self._ready(state)
                self._plan_scope(state, approval.approved_plan_revision, approval.approved_action_scope)
            if outcome_code == "plan_rejected":
                require(state.human_approval.status == ApprovalStatus.REJECTED, "human_rejection_missing")
            if outcome_code == "no_action":
                self._ready(state)
                p = state.diagnostic.validated_findings['prediction']
                require(p['status']=='assessed' and not p['screening_only'] and not p['flagged_components'], "review_required")
            state.outcome.status = "finalized"
            state.outcome.code = outcome_code
            state.outcome.summary = {
                "diagnostic_result_status":state.diagnostic.result_status,
                "handoff_status":state.diagnostic.handoff_status,
                "maintenance_result_status":state.maintenance.result_status,
                "plan_revision":state.maintenance.plan_revision,
                "approval_status":state.human_approval.status,
                "human_approved_action_scope":list(state.human_approval.approved_action_scope),
                "actions_executed":False, "machine_safety_established":False,
            }
            state.supervisor.status = "closed"
            self._emit(state, "investigation_finalized", Actor.SUPERVISOR, Actor.SYSTEM)
        self._mutate(investigation_id, operation)
