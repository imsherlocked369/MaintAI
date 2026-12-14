"""Bounded native Diagnostic delegation; SharedMemory remains authoritative."""

import asyncio
from dataclasses import asdict
import json
import time

from .contracts import ContractError
from .shared_memory import SharedMemory
from .state import TaskStatus


def build_native_diagnostic_tool(memory: SharedMemory, investigation_id: str, *,
                                 diagnostic_factory=None, timeout_seconds=190.0):
    """Create a no-argument framework FunctionTool bound by trusted application code.

    Its return value is curated validated findings, never Agent.as_tool narrative.
    Retrying requires a fresh adapter. No approval operation is exposed to models.
    """
    from agent_framework import tool

    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds < float("inf"):
        raise ValueError("invalid_delegation_timeout")
    memory.get_snapshot(investigation_id)

    def fail_if_current(task_id, error, result_status=None):
        # A cancelled/superseded task must never alter a newer attempt.
        task = memory.get_snapshot(investigation_id).diagnostic
        if task.task_id == task_id and task.task_status == TaskStatus.RUNNING:
            try:
                memory.record_diagnostic_failure(investigation_id, task_id, error, result_status)
            except ContractError:
                pass  # State advanced between the snapshot and checked mutation.

    @tool(name="investigate_machine_native", max_invocations=1, max_invocation_exceptions=1)
    async def investigate_machine_native() -> str:
        """Investigate the assigned machine through native framework execution.

        Return validated decision-support findings. Human approval is mandatory.
        """
        task_id = memory.start_diagnostic_task(investigation_id)
        context = memory.get_snapshot(investigation_id).context
        result = None
        started = time.monotonic()
        try:
            if diagnostic_factory is None:
                from diagnostic_agent.agents.framework_agent import FrameworkDiagnosticAgent
                agent = FrameworkDiagnosticAgent()
            else:
                agent = diagnostic_factory()
            result = await asyncio.wait_for(agent.investigate(
                machine_id=context.machine_id, simulation_time=context.simulation_time,
                source_availability=asdict(context.source_availability)), timeout=timeout_seconds)
            if asyncio.current_task().cancelling():
                raise asyncio.CancelledError
            if time.monotonic() - started >= timeout_seconds:
                raise TimeoutError
            # This mutation verifies both current task ID and the original
            # validated handoff. No asynchronous gap follows its final check.
            memory.record_diagnostic_result(investigation_id, task_id, result)
            return json.dumps(memory.maintenance_input(investigation_id), allow_nan=False)
        except asyncio.CancelledError:
            fail_if_current(task_id, RuntimeError())
            raise
        except Exception as error:
            native_status = result.get("status") if isinstance(result, dict) else None
            if native_status not in ("completed", "limited", "incomplete", "error"):
                native_status = None
            fail_if_current(task_id, error, native_status)
            return json.dumps({"status": "blocked", "code": "native_diagnostic_handoff_unavailable"})

    return investigate_machine_native
