"""Typed state records. SharedMemory owns mutations; callers receive copies."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal


class TaskStatus(StrEnum):
    NOT_REQUESTED = "not_requested"
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"


class ApprovalStatus(StrEnum):
    NOT_REQUESTED = "not_requested"
    REQUESTED = "requested"
    APPROVED = "approved"
    REJECTED = "rejected"
    INVALIDATED = "invalidated"


class Actor(StrEnum):
    SYSTEM = "system"
    SUPERVISOR = "supervisor"
    DIAGNOSTIC = "diagnostic"
    MAINTENANCE = "maintenance"
    HUMAN = "human"


@dataclass(frozen=True)
class SourceAvailability:
    telemetry: bool = True
    errors: bool = True
    maintenance: bool = True
    metadata: bool = True


@dataclass(frozen=True)
class InvestigationContext:
    machine_id: int
    simulation_time: str
    source_availability: SourceAvailability


@dataclass(frozen=True)
class ErrorSummary:
    code: str
    exception_type: str


@dataclass(frozen=True)
class OperationalRestrictions:
    decision_support_only: bool = True
    automatic_machine_control: bool = False
    automatic_maintenance_authorization: bool = False
    human_approval_required: bool = True


@dataclass(frozen=True)
class ValidationSummary:
    validator_version: str
    status: Literal["valid"]
    structured_facts_validated: bool
    llm_interpretation_validated: bool
    total_checks: int
    passed_checks: int
    failed_checks: int


@dataclass
class DiagnosticTask:
    task_id: str | None = None
    task_status: TaskStatus = TaskStatus.NOT_REQUESTED
    result_status: str | None = None
    handoff_status: str | None = None
    validation_summary: ValidationSummary | None = None
    validated_findings: dict[str, Any] | None = None
    error: ErrorSummary | None = None
    private_result_ref: str | None = None


@dataclass
class MaintenanceTask:
    task_id: str | None = None
    diagnostic_task_id: str | None = None
    task_status: TaskStatus = TaskStatus.NOT_REQUESTED
    result_status: str | None = None
    proposed_plan: dict[str, Any] | None = None
    plan_revision: int = 0
    validation_status: str = "not_validated"
    error: ErrorSummary | None = None


@dataclass(frozen=True)
class Delegation:
    task_id: str
    agent: Actor
    timestamp: str
    diagnostic_task_id: str | None = None


@dataclass(frozen=True)
class SupervisorDecision:
    decision_id: str
    timestamp: str
    decision: str
    reason_code: str
    task_id: str | None


@dataclass
class SupervisorState:
    status: str = "open"
    decisions: list[SupervisorDecision] = field(default_factory=list)
    delegations: list[Delegation] = field(default_factory=list)


@dataclass
class HumanApproval:
    approval_id: str | None = None
    status: ApprovalStatus = ApprovalStatus.NOT_REQUESTED
    requested_plan_revision: int | None = None
    requested_action_scope: tuple[str, ...] = ()
    approved_plan_revision: int | None = None
    approved_action_scope: tuple[str, ...] = ()
    approved_by: str | None = None
    approved_at: str | None = None
    reviewed_by: str | None = None
    reviewed_at: str | None = None


@dataclass
class FinalOutcome:
    status: str = "open"
    code: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PayloadReference:
    kind: str
    reference_id: str
    revision: int | None = None


@dataclass(frozen=True)
class CommunicationEvent:
    event_id: str
    investigation_id: str
    timestamp: str
    sender: Actor
    recipient: Actor
    task_id: str | None
    event_type: str
    payload_refs: tuple[PayloadReference, ...]
    state_revision: int


@dataclass
class InvestigationState:
    schema_version: str
    investigation_id: str
    context: InvestigationContext
    created_at: str
    revision: int = 0
    operational_restrictions: OperationalRestrictions = field(default_factory=OperationalRestrictions)
    diagnostic: DiagnosticTask = field(default_factory=DiagnosticTask)
    maintenance: MaintenanceTask = field(default_factory=MaintenanceTask)
    supervisor: SupervisorState = field(default_factory=SupervisorState)
    human_approval: HumanApproval = field(default_factory=HumanApproval)
    outcome: FinalOutcome = field(default_factory=FinalOutcome)
    events: list[CommunicationEvent] = field(default_factory=list)
