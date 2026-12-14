# Microsoft Agent Framework compatibility prototype

This report records the compatibility milestone. The subsequent
[native Diagnostic milestone](native_diagnostic_agent.md) implements the native
specialist and supersedes the earlier planned migration steps below.

Verified on 13 December 2026. This is a compatibility prototype, not the completed
MaintAI three-agent application. Shared Memory already exists in `orchestration/`;
its implementation was inspected rather than assumed. Existing Diagnostic Agent
source, models, data, credentials and historical evaluations were preserved.

## Environment and dependencies

The original `maintai` Conda environment uses Python **3.11.18** and OpenAI SDK
**3.65.0**. Agent Framework was initially absent. All installations for this task
were made in the Git-ignored project `.venv`, without system-site-packages.

`requirements-framework.txt` pins:

| Package | Verified version |
| --- | --- |
| `agent-framework-core` | `1.27.0` |
| `agent-framework-openai` | `1.18.2` |
| `openai` | `3.65.0` |
| `python-dotenv` | `1.2.4` |
| `pytest` | `9.2.0` |

These are Microsoft's actual framework packages, not Semantic Kernel or AutoGen.
Core and OpenAI integration require Python >=3.11; the integration accepts
`openai>=2.25.0,<4`. The combined existing Diagnostic requirements and prototype
requirements resolved successfully. The unchanged Diagnostic requirements were
also installed into `.venv`; `pip check` reported **No broken requirements found**.
This verifies dependency resolution/import compatibility, not every existing
data-processing or model-loading code path. Transitive packages are resolved by
pip rather than fully locked. Package metadata sources:
[core](https://pypi.org/project/agent-framework-core/1.27.0/),
[OpenAI integration](https://pypi.org/project/agent-framework-openai/1.18.2/).

Reproduce in a fresh isolated environment from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r diagnostic_agent/requirements.txt -r requirements-framework.txt
.\.venv\Scripts\python.exe -B -m pytest tests/test_shared_memory.py tests/test_framework_integration.py -v
# Explicit live opt-in; harmless synthetic requests only:
.\.venv\Scripts\python.exe -B -m prototypes.maf_compatibility --api responses
```

The live command reads `diagnostic_agent/.env` with `override=True`, matching the
existing configuration contract. No credentials, endpoint or model identifiers
are hardcoded or included in the report. It writes only the allowlisted new
`docs/framework_compatibility_results.json`; prior prototype attempts are retained
inside that file. It never writes into historical Diagnostic evaluation folders.

## Current supported Python APIs

Documentation was read from the current official Microsoft Learn site, and the
listed Python APIs/signatures were checked against the installed pinned packages.
Documentation/import inspection does not imply live testing of every capability.

| Capability | Supported API and verification |
| --- | --- |
| Agent creation | `Agent(client=..., instructions=..., tools=...)`, `await agent.run(...)`; live verified. |
| Chat Completions | `agent_framework.openai.OpenAIChatCompletionClient(async_client=..., model=...)`; live verified. |
| Responses | `agent_framework.openai.OpenAIChatClient(async_client=..., model=...)`; live verified. |
| Custom function tools | Typed Python callables or `@tool`; schema generation and automatic invocation live verified. |
| Delegation | `specialist.as_tool(name=..., description=...)` supplied to a Supervisor's tools; two live routes verified. This pinned implementation streams specialist runs internally. |
| Executors | `Executor`, `@handler`, `WorkflowContext`, `WorkflowBuilder(start_executor=...)`; imports/signatures verified, application workflow not built. |
| Sessions | `agent.create_session()`, `AgentSession`, `session.state`; sessions used by the prototype. Persistence not implemented. |
| Workflow state | `ctx.set_state(key, value)`, `ctx.get_state(key)`; inspected, not used as a second investigation store. |
| Human interaction | `await ctx.request_info(request_data=..., response_type=...)`, `@response_handler`, request-info events and resume responses; documented/signature checked, no authenticated human UI implemented. |
| Tracing | Chat/function middleware used for safe counters and tool names. `enable_instrumentation(enable_sensitive_data=False)` and `configure_otel_providers(...)` are available; no telemetry exporter configured. |

Official references:
[agent creation](https://learn.microsoft.com/en-us/agent-framework/get-started/your-first-agent),
[OpenAI clients](https://learn.microsoft.com/en-us/agent-framework/integrations/by-component/model-providers/openai),
[function tools](https://learn.microsoft.com/en-us/agent-framework/agents/tools/function-tools),
[agent-as-tool delegation](https://learn.microsoft.com/en-us/agent-framework/agents/tools/),
[agents in workflows](https://learn.microsoft.com/en-us/agent-framework/workflows/agents-in-workflows),
[sessions and memory](https://learn.microsoft.com/en-us/agent-framework/get-started/memory),
[workflow state](https://learn.microsoft.com/en-us/agent-framework/concepts/workflows/state),
[human interaction](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop),
[observability](https://learn.microsoft.com/en-us/agent-framework/workflows/observability).

## Actual live results and selected client

The latest recorded run used native `Agent.as_tool()` delegation:

| Probe | Chat Completions | Responses |
| --- | --- | --- |
| Basic response | Passed; 1 model request | Passed; 1 model request |
| Automatic deterministic addition tool | Passed; 2 requests, 1 tool result sent back | Passed; 2 requests, 1 tool result sent back |
| Supervisor chooses ArithmeticSpecialist | Passed; 4 requests, 2 tool invocations/results | Passed; 4 requests, 2 tool invocations/results |
| Supervisor chooses SafetySpecialist | Route/tool round trips passed; final phrase assertion failed | Passed; 4 requests, 2 tool invocations/results |

**Select `OpenAIChatClient` (Responses) for new framework agents:** all four probes
passed on the configured backend. Keep the existing Diagnostic Agent's working
Chat Completions loop unchanged during adapter integration. These results establish
only the tested text/function-tool/session/streaming paths, not hosted tools,
remote storage, structured-output support or every OpenAI feature.

The two Supervisor requests expose both specialist tools with automatic tool
selection. There is no Python `if request then specialist` router. The model chose
`consult_arithmetic -> compute_total` for addition and
`consult_safety -> read_safety_policy` for approval policy. The framework executes
the specialists, sends tool results back to their models and returns specialist
answers to the Supervisor for final synthesis. Specialists are harmless prototype
roles, not implemented MaintAI Diagnostic/Maintenance agents.

The arithmetic check verifies `42` and the deterministic receipt. The safety
check verifies the final policy meaning using the fragments `human approval` and
`required`, independently of the observed tool path and return messages. Chat
Completions included `human approval` but omitted `required` in its latest final
answer. This is an output-check failure, not evidence that the endpoint lacks
Chat Completions or delegation support. Even the passing phrase checks do not
constitute full semantic or safety validation of LLM narrative.

Earlier failed probes are retained in `previous_attempts`: an initial fixture
incorrectly imposed a lifetime one-invocation limit on tools reused across cases,
and the safety assertion originally required an exact receipt that the model
paraphrased. A non-streaming framework function-tool delegation variant was also
tried. Native `as_tool()` works after correcting the fixture; no streaming
incompatibility was established. No failed attempt is represented as a pass.

Each case has a 90-second deadline, 30-second SDK request timeout and zero SDK
retries. Shared middleware caps requests at 8 and tool executions at 4 per case.
Native framework invocation configuration additionally sets 4 iterations,
2 function calls and an 80-second duration budget per invocation, disables parallel
tool invocation and detailed errors, and rejects unknown tool calls. Native
function/duration limits are best-effort; application middleware supplies the
global nested-execution limits. No physical-action tool exists.

## Diagnostic Agent adapter and migration assessment

`orchestration/framework_diagnostic.py` provides:

```python
build_diagnostic_tool(memory: SharedMemory, investigation_id: str,
                      *, diagnostic_factory=None)
```

It returns a real framework `FunctionTool` named `investigate_machine` with **no
model-visible arguments**, bound by trusted application code to an existing
investigation. The optional factory is a trusted testing seam, not a tool field.

When explicitly invoked, it starts a unique task and calls the existing agent:

```python
from diagnostic_agent.agents.diagnostic_agent import DiagnosticAgent

agent = DiagnosticAgent(verbose=False)
result = agent.investigate(
    machine_id=context.machine_id,
    simulation_time=context.simulation_time,
    source_availability=asdict(context.source_availability),
)
memory.record_diagnostic_result(investigation_id, task_id, result)
return memory.maintenance_input(investigation_id)
```

The real call is lazy and offloaded with `asyncio.to_thread`; it was **not run**
during this task. Offline tests inject a fake agent returning an in-memory copy
of stored DEV02 evidence. Raw results remain local to the adapter; Shared Memory
accepts only validated `supervisor_handoff.trusted_report` findings through its
existing explicit nested projection and context checks. No original validator
is incorrectly rerun on a stripped report. Blocked/malformed/mismatched results
produce only a fixed blocked response; exceptions are sanitized in state.

The model cannot select another machine, rewrite time/availability, inject a
free-form investigation request or approve maintenance through this tool. Each
adapter instance allows one invocation; trusted retries create a fresh adapter.
The original gateway, tool selection, limits, builder, validator and safety flags
remain inside the legacy agent. A cancelled adapter cannot accept a late worker
result, although cancelling an async wait cannot stop an already running thread
or remote request. Production cancellation needs a reviewed execution policy.

An adapter is sufficient for genuine **framework-owned orchestration** when a
framework Supervisor dynamically selects it: framework execution is responsible
for routing, invocation and subsequent synthesis. It does not make the legacy
Diagnostic LLM loop a native framework `Agent`. The assignment wording alone
does not establish whether an externally wrapped agent satisfies the examiner's
interpretation of framework use for every agent.

For strict final compliance, review a follow-up native Diagnostic specialist:
use framework `Agent` for LLM/tool execution, expose the existing eight tools
through the trusted ToolGateway, and retain the original builder, validator and
curated handoff boundary. Preserve the standalone implementation and historical
evidence. Do not copy raw diagnostic narrative into the specialist's public tool
result; use the application projection even if wrapping a native agent. A full
loop migration was not performed and should be reviewed before implementation.

## One authoritative state and human approval

Existing `SharedMemory` remains authoritative. Framework sessions carry only
conversation context and references such as investigation ID, task ID and last
observed revision. Framework workflow state, if used, should hold the same
references, not another mutable investigation record. Fresh sessions/workflows
belong to each investigation; agents receive filtered views rather than entire
snapshots. Tools close over trusted context, and every state mutation is checked
by application code. Sender labels/session contents are not authentication.

Keep immutable machine/time/source availability, qualified evidence references
and plan-specific approval in Shared Memory. A session replay cannot restore or
grant approval. Model-generated plans and synthesis remain unvalidated until the
application's structural checks and authenticated human review are completed.

For human interaction, use a workflow executor to call
`request_human_approval(investigation_id, plan_revision, action_scope)`, emit a
typed `request_info` event, and pause. An authenticated application UI supplies
the human decision, opaque subject ID and exact requested scope/revision. The
response handler calls `record_human_decision`; stale revisions or changed scope
are rejected. Changed diagnosis/plans invalidate approval. Do not expose that
mutation as an LLM tool. Native tool-approval prompts alone do not replace the
application's plan revision/scope checks. No physical execution is implemented.

Tracing should retain only event IDs, task/reference IDs, role/tool names,
statuses and timing. Leave sensitive-data capture and raw message events off;
do not export diagnostic prompts/evidence/arguments through framework telemetry.

## Offline verification

Final command:

```text
.venv\Scripts\python.exe -B -m pytest tests/test_shared_memory.py tests/test_framework_integration.py -v
98 collected; 98 passed; 0 failed; 0 skipped (12.44 seconds)
```

This includes 85 existing Shared Memory tests and 13 new integration tests.
Mock transports exercise real framework non-streaming and streamed nested tool
execution without network access. Adapter tests cover immutable bound context,
successful curated projection, blocked/missing/mismatched handoffs, source
availability mismatch, exception sanitization and cancellation. The stored DEV02
file is read only. The first adapter-test run had fixture-envelope mistakes;
those tests were corrected to consume its `investigation` member before the
successful final suite. This is not a new Diagnostic evaluation.

## Assignment compliance and next implementation steps

| Mandatory requirement | Current evidence and status |
| --- | --- |
| Use an agent framework | **Newly verified:** actual Microsoft Agent Framework agents/tools/delegation. Final MaintAI integration is planned. |
| Fully agentic system | **Not yet satisfied end to end:** existing autonomous Diagnostic plus model-driven prototype routing; complete domain planning/replanning/synthesis still planned. Bounded execution and human approval remain intentional controls. |
| At least three different agents | **Planned for MaintAI:** Supervisor, Diagnostic and Maintenance. The prototype's three LLM roles prove mechanics, not completion of those domain roles. |
| Multi-agent orchestration pattern | **Newly verified prototype:** hierarchical Supervisor-to-specialist delegation with two permitted routes. Domain routing remains planned. |
| At least one tool call | **Already implemented** in Diagnostic; **newly verified** in framework execution with actual tool-result round trips. |
| No reuse from assignments 2 and 3 | **Not established:** their code/provenance was not supplied or audited. Requires author confirmation and provenance evidence before claiming compliance. |
| Executable code without errors | **Verified within scope:** passing offline suite and full successful Responses probe set. Complete three-agent executable and final evaluation are pending; failed earlier probes remain disclosed. |
| Public GitHub or source ZIP | Repository was previously reported public; new work is local and uncommitted. No visibility check/change or upload was performed here. Publication of the final deliverable remains pending. |
| Final report and agent documentation table | This compatibility report/table is supplied. The complete final project report and final three-agent documentation remain pending. |

Minimal path to the complete system, subject to review:

1. Approve the tested package pins and Responses client; decide whether the
   Diagnostic adapter is sufficient for the examiner or approve a native-loop
   integration preserving the existing trusted gateway/report/validator.
2. Implement the framework Supervisor with a bounded set of delegation/read-view
   tools. Let its LLM select diagnosis, maintenance planning, more evidence or
   human review according to state; application code enforces permitted actions.
3. Agree the provisional Maintenance output schema with the teammate and connect
   their distinct LLM-based framework agent to the curated input view. Validate
   proposed structured plans without treating prose or proposals as authorization.
4. Connect Shared Memory references, authenticated human review pause/resume,
   revision-bound approval and structured final outcomes; keep narrative separate
   from verified findings and never execute physical actions automatically.
5. Add bounded offline integration/error/replanning tests, then run only approved
   development scenarios. Prepare the final three-agent executable, report,
   agent table, code-origin evidence and publication package. Reserved final
   scenarios require separate authorization.

No Supervisor production implementation, Maintenance Agent, full Diagnostic
migration, retraining, dataset generation, reserved-scenario run, commit or push
was performed by this task.
