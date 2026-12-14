"""Optional framework tool adapter preserving the Diagnostic Agent boundary.

The trusted application binds context and owns SharedMemory. No model-supplied
machine ID, timestamp, availability, free-form request, or approval is accepted.
This module does not import Agent Framework until a tool is explicitly built.
"""

import asyncio
from dataclasses import asdict
import json

from .shared_memory import SharedMemory


def build_diagnostic_tool(memory: SharedMemory, investigation_id: str, *, diagnostic_factory=None):
    """Return a framework FunctionTool for one application-bound investigation.

    diagnostic_factory is a trusted dependency-injection seam, never an LLM
    argument. The real agent is created lazily and keeps its existing bounds,
    ToolGateway, report builder, and validator. Invocation is opt-in.
    """
    from agent_framework import tool

    # Fail before exposing the tool if the trusted ID does not exist.
    memory.get_snapshot(investigation_id)

    @tool(name="investigate_machine", max_invocations=1, max_invocation_exceptions=1)
    async def investigate_machine() -> str:
        """Investigate the bound machine; return only validated structured findings.

        This decision-support operation never authorizes or executes maintenance.
        """
        task_id = memory.start_diagnostic_task(investigation_id)
        context = memory.get_snapshot(investigation_id).context

        def invoke():
            if diagnostic_factory is None:
                from diagnostic_agent.agents.diagnostic_agent import DiagnosticAgent
                agent = DiagnosticAgent(verbose=False)
            else:
                agent = diagnostic_factory()
            return agent.investigate(
                machine_id=context.machine_id,
                simulation_time=context.simulation_time,
                source_availability=asdict(context.source_availability),
            )

        try:
            # Only the worker invokes the legacy agent. State mutation happens
            # after await, so cancelled/late workers cannot commit late results.
            result = await asyncio.to_thread(invoke)
            memory.record_diagnostic_result(investigation_id, task_id, result)
        except asyncio.CancelledError:
            memory.record_diagnostic_failure(investigation_id, task_id, RuntimeError())
            raise
        except Exception as error:
            memory.record_diagnostic_failure(investigation_id, task_id, error)
            return json.dumps({"status": "blocked", "code": "diagnostic_handoff_unavailable"})
        return json.dumps(memory.maintenance_input(investigation_id), allow_nan=False)

    return investigate_machine
