"""Native framework Supervisor with state-checked dynamic specialist delegation."""

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import time

from agent_framework import Agent, AgentSession, ChatMiddleware
from agent_framework.openai import OpenAIChatClient
from dotenv import load_dotenv
from openai import AsyncOpenAI

from orchestration import ApprovalStatus, ContractError, SharedMemory, TaskStatus
from orchestration.contracts import require
from .supervisor_prompt import DEFAULT_OBJECTIVE, SUPERVISOR_PROMPT
from .supervisor_tools import (
    HumanReviewDecision, SupervisorStopped, SupervisorTools, filtered_view,
    outcome_from_state, pause_for_review,
)


@dataclass(frozen=True)
class SupervisorLimits:
    max_model_requests: int = 12
    max_tool_invocations: int = 12
    max_diagnostic_attempts: int = 2
    max_maintenance_attempts: int = 2
    timeout_seconds: float = 420.0
    max_output_tokens: int = 1024

    def __post_init__(self):
        for value in (self.max_model_requests, self.max_tool_invocations,
                      self.max_diagnostic_attempts, self.max_maintenance_attempts, self.max_output_tokens):
            if type(value) is not int or value < 1: raise ValueError("invalid_supervisor_limit")
        if type(self.timeout_seconds) not in (int, float) or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("invalid_supervisor_deadline")


@dataclass
class _Runtime:
    """Execution/session metadata only; no copies of authoritative findings/plans."""
    investigation_id: str
    limits: SupervisorLimits
    started: float = field(default_factory=time.monotonic)
    active: bool = False
    busy: bool = False
    requests: int = 0
    requested_tools: int = 0
    tools: int = 0
    diagnostic_attempts: int = 0
    maintenance_attempts: int = 0
    routing: list = field(default_factory=list)
    specialists: list = field(default_factory=list)
    stop_code: str | None = None
    session: AgentSession = field(default_factory=AgentSession)
    tool_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_action: tuple | None = None
    repeated: int = 0
    sdk: object = None
    model_id: str | None = None
    review_workflow: object = None
    review_request_id: str | None = None
    narrative: str | None = None
    usage: dict = field(default_factory=lambda: {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "usage_available": True})

    @property
    def deadline(self): return self.started + self.limits.timeout_seconds


class _SupervisorObserver(ChatMiddleware):
    def __init__(self, bound): self.bound = bound

    async def process(self, context, call_next):
        b, r = self.bound, self.bound.run
        b.check()
        if r.stop_code: raise SupervisorStopped(r.stop_code)
        if (context.options or {}).get("tool_choice") == "none":
            r.stop_code = "framework_forced_finalization"
            raise SupervisorStopped(r.stop_code)
        if r.requests >= r.limits.max_model_requests:
            r.stop_code = "supervisor_model_budget_exhausted"
            raise SupervisorStopped(r.stop_code)
        r.requests += 1
        await call_next()
        response = context.result
        for target, source in (("prompt_tokens", "input_token_count"),
                               ("completion_tokens", "output_token_count"), ("total_tokens", "total_token_count")):
            value = (response.usage_details or {}).get(source)
            if type(value) is int and value >= 0 and r.usage[target] is not None:
                r.usage[target] += value
            else:
                r.usage[target] = None
                r.usage["usage_available"] = False
        calls = [c for m in response.messages for c in m.contents if c.type == "function_call"]
        r.requested_tools += len(calls)
        if response.finish_reason not in ("stop", "tool_calls"):
            r.stop_code = "supervisor_provider_incomplete"
        elif r.requested_tools > r.limits.max_tool_invocations:
            r.stop_code = "supervisor_tool_request_budget_exhausted"
        elif any(c.name not in {t.name for t in b.build()} for c in calls):
            r.stop_code = "unknown_supervisor_tool"
        if r.stop_code: raise SupervisorStopped(r.stop_code)


class SupervisorAgent:
    """Trusted application entry point; no physical actions or model self-approval.

    maintenance_invoker, when supplied, is an async callable taking the curated
    maintenance input and returning the provisional {actions: [...]} proposal.
    Its caller must supply a real specialist in production, not a test double.
    """

    def __init__(self, memory=None, *, limits=None, diagnostic_factory=None,
                 maintenance_invoker=None, async_client=None, model_id=None):
        self.memory = memory if memory is not None else SharedMemory()
        self.limits = limits or SupervisorLimits()
        if not isinstance(self.limits, SupervisorLimits): raise ValueError("invalid_limits_type")
        if async_client is not None and (not isinstance(model_id, str) or not model_id.strip()):
            raise ValueError("injected_client_requires_model_id")
        self.diagnostic_factory = diagnostic_factory
        self.maintenance_invoker = maintenance_invoker
        self._sdk, self._model_id = async_client, model_id
        self._runs = {}

    def _client(self):
        if self._sdk is not None: return self._sdk, self._model_id, False
        load_dotenv(Path(__file__).resolve().parents[1] / "diagnostic_agent/.env", override=True)
        values = {k: os.getenv(k, "").strip() for k in ("LEHMUS_API_KEY", "LEHMUS_BASE_URL", "LEHMUS_MODEL")}
        if not all(values.values()): raise ValueError("missing_local_llm_configuration")
        return AsyncOpenAI(api_key=values["LEHMUS_API_KEY"], base_url=values["LEHMUS_BASE_URL"],
                           timeout=30.0, max_retries=0), values["LEHMUS_MODEL"], True

    def _build_agent(self, bound):
        r = bound.run
        client = OpenAIChatClient(async_client=r.sdk, model=r.model_id,
            middleware=[_SupervisorObserver(bound)], function_invocation_configuration={
                "max_iterations": r.limits.max_model_requests + 1,
                "max_function_calls": r.limits.max_tool_invocations + 1,
                "max_duration_seconds": r.limits.timeout_seconds + 1,
                "allow_concurrent_invocation": False, "include_detailed_errors": False,
                "terminate_on_unknown_calls": True,
            })
        return Agent(client=client, name="SupervisorAgent", instructions=SUPERVISOR_PROMPT,
                     tools=bound.build(), default_options={"tool_choice": "auto", "store": False,
                                                           "max_tokens": r.limits.max_output_tokens})

    async def investigate(self, machine_id, simulation_time, objective=DEFAULT_OBJECTIVE,
                          source_availability=None):
        require(isinstance(objective, str) and bool(objective.strip()), "invalid_objective")
        iid = self.memory.create_investigation(machine_id, simulation_time, source_availability)
        return await self.run(iid, objective)

    async def run(self, investigation_id, objective=DEFAULT_OBJECTIVE):
        require(isinstance(objective, str) and bool(objective.strip()), "invalid_objective")
        self.memory.get_snapshot(investigation_id)
        r = self._runs.setdefault(investigation_id, _Runtime(investigation_id, self.limits))
        require(not r.busy, "supervisor_already_running")
        s = self.memory.get_snapshot(investigation_id)
        if s.outcome.status != "open": return self._result(r)
        if s.human_approval.status == ApprovalStatus.REQUESTED:
            if r.review_request_id is None: await pause_for_review(self.memory, r)
            return self._result(r)
        return await self._execute(r, objective)

    async def _execute(self, r, objective):
        r.busy, r.active = True, True
        sdk, owned = None, False
        bound = SupervisorTools(self.memory, r, self.diagnostic_factory, self.maintenance_invoker)
        try:
            sdk, model, owned = self._client()
            r.sdk, r.model_id = sdk, model
            agent = self._build_agent(bound)
            r.session.state["maintai"] = {"investigation_id": r.investigation_id,
                                           "revision": self.memory.get_snapshot(r.investigation_id).revision}
            import json
            response = await asyncio.wait_for(agent.run(
                "INVESTIGATION OBJECTIVE:\n" + objective + "\nFILTERED AUTHORITATIVE STATE:\n"
                + json.dumps(bound.view(), allow_nan=False), session=r.session),
                timeout=max(0.001, r.deadline - time.monotonic()))
            if asyncio.current_task().cancelling(): raise asyncio.CancelledError
            r.narrative = response.text
            r.stop_code = "model_ended_without_structured_outcome"
            self._abort(r)
        except asyncio.CancelledError:
            r.stop_code = "supervisor_cancelled"
            self._abort(r, cancelled=True)
            raise
        except SupervisorStopped as error:
            if str(error) not in ("state_finalized", "awaiting_human_review"):
                r.stop_code = r.stop_code or str(error)
                self._abort(r)
        except TimeoutError:
            r.stop_code = "investigation_deadline"
            self._abort(r)
        except Exception:
            r.stop_code = "supervisor_execution_failed"
            self._abort(r)
        finally:
            r.active, r.busy = False, False
            if owned and sdk is not None: await sdk.close()
            r.sdk = None
        s = self.memory.get_snapshot(r.investigation_id)
        if s.outcome.status == "open" and s.human_approval.status == ApprovalStatus.REQUESTED:
            await pause_for_review(self.memory, r)
        return self._result(r)

    def _abort(self, r, cancelled=False):
        iid = r.investigation_id
        s = self.memory.get_snapshot(iid)
        if s.outcome.status != "open": return
        owned_tasks = {entry["task_id"] for entry in r.specialists}
        if s.diagnostic.task_status == TaskStatus.RUNNING and s.diagnostic.task_id in owned_tasks:
            self.memory.record_diagnostic_failure(iid, s.diagnostic.task_id, RuntimeError())
        if s.maintenance.task_status == TaskStatus.RUNNING and s.maintenance.task_id in owned_tasks:
            self.memory.record_maintenance_failure(iid, s.maintenance.task_id, RuntimeError())
        s = self.memory.get_snapshot(iid)
        if s.diagnostic.task_status == TaskStatus.RUNNING or s.maintenance.task_status == TaskStatus.RUNNING:
            return  # A newer trusted controller owns that task; never alter it.
        self.memory.record_supervisor_decision(iid, "hold", "task_failed")
        self.memory.finalize_investigation(iid, "cancelled" if cancelled else "blocked")

    async def resume(self, investigation_id, *, request_id, plan_revision, action_scope,
                     approved, approved_by):
        """Trusted host only: authenticate the human outside this method.

        UUID subject IDs and Python calls are not authentication. Never register
        this operation as an agent tool or trust a model-supplied response.
        """
        r = self._runs.get(investigation_id)
        require(type(approved) is bool and type(plan_revision) is int, "invalid_human_decision")
        require(r is not None and r.review_workflow is not None, "no_pending_human_workflow")
        require(not r.busy and request_id == r.review_request_id, "stale_human_request")
        a = self.memory.get_snapshot(investigation_id).human_approval
        require(a.status == ApprovalStatus.REQUESTED and a.requested_plan_revision == plan_revision
                and isinstance(action_scope, (list, tuple))
                and tuple(sorted(action_scope)) == a.requested_action_scope, "stale_human_scope")
        if time.monotonic() >= r.deadline:
            r.stop_code = "investigation_deadline"
            self._abort(r)
            return self._result(r)
        result = await r.review_workflow.run(responses={request_id: HumanReviewDecision(
            plan_revision, tuple(action_scope), approved, approved_by)})
        require(result.get_outputs() == [{"human_decision_recorded": True}], "human_response_not_recorded")
        r.review_request_id = None
        return await self.run(investigation_id, "Consolidate the externally recorded human decision; execute no actions.")

    def _result(self, r):
        view = filtered_view(self.memory, r.investigation_id, self.maintenance_invoker is not None)
        awaiting = view["outcome"]["status"] == "open" and view["human_review"]["status"] == ApprovalStatus.REQUESTED
        return {"status": "awaiting_human_review" if awaiting else
                "completed" if view["outcome"]["status"] == "finalized" and not r.stop_code else "incomplete",
                "outcome_code": outcome_from_state(self.memory, r.investigation_id), "state": view,
                "human_request_id": r.review_request_id if awaiting else None,
                "supervisor_narrative": {"status": "unvalidated", "text": r.narrative},
                "execution": {"termination_code": r.stop_code,
                    "supervisor_model_requests": r.requests, "supervisor_tool_requests": r.requested_tools,
                    "supervisor_tool_invocations": r.tools, "diagnostic_attempts": r.diagnostic_attempts,
                    "maintenance_attempts": r.maintenance_attempts, "routing": deepcopy(r.routing),
                    "specialist_invocations": deepcopy(r.specialists), "token_usage": dict(r.usage),
                    "elapsed_seconds": round(time.monotonic() - r.started, 3)},
                "safety": {"decision_support_only": True, "human_approval_required": True,
                           "actions_executed": False, "automatic_machine_control": False,
                           "physical_failure_confirmed": False, "machine_safety_established": False}}
