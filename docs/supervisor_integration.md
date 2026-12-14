# Native Supervisor integration milestone

Verified on 14 December 2026 using Python 3.11.18,
`agent-framework-core==1.27.0`, `agent-framework-openai==1.18.2` and
`openai==3.65.0` in the existing ignored `.venv`. The original `maintai` Conda
environment was preserved. No additional packages were installed.

## Architecture and ownership

`supervisor_agent/` implements a real Microsoft Agent Framework `Agent` using
`OpenAIChatClient` and Responses. The framework owns model interaction and the
function-tool loop. The model chooses permitted actions from the objective and
current state. There is no scenario-ID router or fixed diagnosis/planning pipeline.

The native Diagnostic Agent is delegated through the existing
`orchestration.native_diagnostic.build_native_diagnostic_tool`. The Supervisor
does not rewrite its loop, gateway, tools, evidence builder or validator. The
registered wrapper applies attempt/deadline limits and records safe metrics;
the existing adapter validates and commits findings before returning them.

SharedMemory remains the single authoritative investigation store. The Supervisor
keeps only execution counters, framework sessions, pending workflow references
and safe routing telemetry. It does not keep a second copy of mutable findings,
maintenance plans or approval authority. Fresh independent investigations have
fresh sessions and IDs. Session state carries investigation/revision references;
filtered tool views are reread from SharedMemory.

The actual Maintenance Agent is absent. Production returns an explicit unavailable
result; no dummy LLM agent or fabricated plan is substituted. The complete
three-agent application is therefore not yet operational.

## Public application interface

Canonical import:

```python
from supervisor_agent import SupervisorAgent, SupervisorLimits
```

Signatures:

```text
SupervisorAgent(memory=None, *, limits=None, diagnostic_factory=None,
                maintenance_invoker=None, async_client=None, model_id=None)
async investigate(machine_id, simulation_time, objective=DEFAULT_OBJECTIVE,
                  source_availability=None)
async run(investigation_id, objective=DEFAULT_OBJECTIVE)
async resume(investigation_id, *, request_id, plan_revision, action_scope,
             approved, approved_by)
```

`investigate` creates trusted immutable context using SharedMemory. `run` operates
on an application-created investigation. Reusing the same Supervisor instance
retains cumulative execution/attempt budgets for that investigation. Only one
active execution is permitted per investigation. Injected clients and factories
are trusted dependencies, never model arguments. Injected SDK clients remain
caller-owned; the default client is closed after each active run/resume.

The default client loads `diagnostic_agent/.env` with `override=True`, matching
existing configuration precedence. It uses zero SDK retries, a 30-second request
timeout and `store=False`. Framework sensitive-data tracing is not enabled.

Example application invocation, requiring local datasets and API configuration:

```python
import asyncio
from orchestration import SharedMemory
from supervisor_agent import SupervisorAgent

async def main():
    memory = SharedMemory()
    supervisor = SupervisorAgent(memory)  # real Diagnostic; Maintenance unavailable
    result = await supervisor.investigate(
        machine_id=11, simulation_time="2015-12-15 14:00:00",
        objective="Assess the machine and coordinate evidence-based decision support.",
    )
    print(result["outcome_code"])

if __name__ == "__main__":
    asyncio.run(main())
```

## Registered framework tools

All six tools use strict Pydantic schemas with extra properties forbidden.
Investigation ID, machine/time/source availability, approval status and human
identity cannot be supplied or overridden by the model.

| Tool | Model arguments | State effect |
| --- | --- | --- |
| `inspect_investigation` | None | Reads filtered state; records a context-reference event. |
| `investigate_machine_native` | None | Initial native Diagnostic delegation through the validated adapter. |
| `request_additional_diagnosis` | Coded reason: missing evidence, conflicting evidence or specialist failure | Fresh adapter/task ID for another whole-context diagnostic attempt. |
| `request_maintenance_plan` | None | Passes the curated Maintenance input to the injected specialist, or records unavailability. |
| `request_human_review` | Exact `plan_revision`, explicit `action_scope` | Requests approval and pauses through a framework workflow. Never grants approval. |
| `finalize_investigation` | One supported coded outcome | Checks authoritative state and finalizes using existing SharedMemory codes. |

Additional diagnosis cannot request a particular sensor/component or change
availability. The existing native adapter exposes only a whole-context default
investigation. The coded retry reason is a routing record, not a claim that a
focused evidence request was delivered. Repeating the same snapshot need not
resolve missing sources or improve the result.

## Dynamic routing and consolidated results

The Supervisor receives the objective plus a filtered initial view and can choose
different permitted sequences. It can inspect, diagnose, assess limitations,
retry, seek planning, request review or select a terminal outcome. Application
checks constrain those choices without replacing the model with a fixed router.

No-flag monitoring requires a validated, assessed, nonscreening prediction with
no flags. Single/multiple flags are retained in the curated findings supplied
to Maintenance. Degraded data retains its limitations; screening-only or blocked
predictions cannot support human review of repair/replacement actions. Plans may
cover an explicitly limited action scope; structural acceptance does not prove
that every flagged component was adequately addressed.

Supervisor choices are recorded as existing coded SharedMemory decisions and
communication events with task/payload references. Qualified diagnostic evidence
references remain `investigation_id + diagnostic_task_id + evidence_id`. Routing
telemetry records actual selected tools, return/rejection codes and before/after
revisions. No private chain-of-thought is requested or stored.

Final results contain:

- `status`: coordinated completion, incomplete execution or `awaiting_human_review`.
- `outcome_code`, derived from authoritative state rather than free-form narrative.
- `state`: filtered context, validated findings, tasks, proposed plan, approval
  scope/status, decisions, events and final outcome.
- `execution`: actual Supervisor requests/tools, specialist attempts, observed
  native Diagnostic metrics, usage and elapsed wall-clock time.
- `supervisor_narrative`: separately marked unvalidated; normally absent when the
  model selects the explicit finalization tool.
- `safety`: decision-support restrictions and explicit absence of physical actions.

The model's finalization choice maps to existing state codes:

| Public outcome | Authoritative code/basis |
| --- | --- |
| `monitoring_recommended` | `no_action`, with the existing no-flag/nonscreening checks |
| `further_evidence_required` | `review_required`, with validated findings |
| `maintenance_planning_unavailable` | `blocked`, with an actual recorded unavailable Maintenance attempt |
| `prediction_blocked` | `blocked`, with validated quality evidence blocking prediction |
| `investigation_failed` | `blocked`, with a recorded specialist failure |
| `investigation_incomplete` | `blocked`/`cancelled` or an open task owned by a newer trusted controller |
| `maintenance_plan_approved` / `maintenance_plan_rejected` | Existing exact-scope human decision and corresponding final code |
| `maintenance_proposal_awaiting_human_review` | Approval requested while the authoritative investigation remains open |

State facts determine the public description when codes overlap. `completed`
means the Supervisor completed coordination using a checked outcome; it does not
mean an unavailable specialist ran, maintenance occurred or machine safety was
established. Natural narrative-only responses, forced framework finalization,
incomplete provider responses and exhausted budgets never count as successful
structured completion. Optional Diagnostic sections can remain `not_assessed`;
the validated handoff does not imply all eight tools were necessary or executed.

## Maintenance integration protocol

Supply a real async callable:

```text
maintenance_invoker(curated_input: dict) -> Awaitable[dict]
```

Input is exactly the existing `SharedMemory.maintenance_input()` contract. Output
is the provisional `{ "actions": [...] }` schema from
[the communication contract](agent_communication_contract.md): coded action IDs,
components, actions, priorities and current qualified evidence references. A
proposal cannot include approval claims or unrestricted narrative. SharedMemory
performs the existing structural projection/checks and stale-task validation.

The teammate must confirm this provisional output contract and supply their
actual native LLM-based Maintenance implementation. Their internal model/tool
budgets must also be bounded; the Supervisor bounds invocation attempts and
wall-clock duration but cannot count hidden LLM requests inside an arbitrary
injected callable. Unknown maintenance usage is reported as unknown, not invented.
With no callable, the task is recorded failed with `MaintenanceUnavailable`,
the tool returns `unavailable`, and Maintenance model requests are exactly zero.
Deterministic proposal generators exist only in the offline test module.

## Human review pause and resume

`request_human_review` checks the current proposed plan, its exact revision and
scope, then calls existing `request_human_approval`. The Supervisor stops issuing
model requests. A small framework `Executor` emits a typed request using
`WorkflowContext.request_info`; its `@response_handler` records a decision only
when a trusted application resumes the framework workflow. Only IDs, revision
and action scope are carried by the workflow; SharedMemory owns approval state.

The application receives `status="awaiting_human_review"` and a framework
`human_request_id`. After independently authenticating the human, it can call:

```python
result = await supervisor.resume(
    investigation_id,
    request_id=human_request_id,
    plan_revision=requested_revision,
    action_scope=requested_scope,
    approved=human_decision,
    approved_by=authenticated_subject_uuid,
)
```

This operation is **not** registered as a model-callable tool. A role string,
UUID or Python method call is not authentication; authentication and authorization
must be provided by the future host/UI. Resume validates the original framework
request, approval ID, exact current revision/scope and an explicit Boolean human
decision. Changed diagnosis/plans invalidate approval. A human decision still
does not mark a proposal physically validated or execute an action.

Sessions and workflow references are in memory. There is no durable checkpoint,
human UI or identity system in this milestone. Restarting loses pending runtime
requests. The overall wall-clock deadline includes time awaiting a human; an
expired investigation is safely closed rather than approving a stale plan.

The implementation uses the installed APIs described by Microsoft's
[human-interaction documentation](https://learn.microsoft.com/en-us/agent-framework/workflows/human-in-the-loop)
and [middleware documentation](https://learn.microsoft.com/en-us/agent-framework/concepts/agents/middleware/).

## Bounds and failure handling

`SupervisorLimits` defaults are 12 Supervisor model requests, 12 requested tool
calls/actual tool invocations, 2 Diagnostic attempts, 2 Maintenance attempts,
420 seconds overall and 1024 output tokens per Supervisor response. Counters do
not reset on resume. Native framework limits sit beyond the stricter application
bounds; a forced no-tools fallback is rejected. Parallel function invocation is
disabled and bound tools also serialize mutations with a run-local lock.

Each default Diagnostic attempt retains its existing 15 model-request/20-tool
budgets and at most 180 seconds; the existing adapter has at most 190 seconds,
clamped to the remaining overall deadline. Thus native nested Diagnostic requests
are bounded as well as Supervisor requests. Injected Maintenance calls are bounded
to at most 190 seconds or the remaining deadline. Repeated non-progressing tool
actions terminate safely. Forbidden arguments and attempted self-approval are
rejected by strict schemas; unknown tools fail closed.

Cancellation propagates to the host and cleans up only tasks owned by that run.
Stale results cannot overwrite a newer task. A Maintenance callable that suppresses
cancellation cannot commit a late proposal; cancellation/deadline checks precede
state mutation. Native Diagnostic worker threads can still finish privately after
cancellation, as documented in its existing boundary, but cannot update cancelled
SharedMemory tasks. Newer tasks owned by another trusted controller are left
untouched rather than cancelled or finalized by the old Supervisor.

## Actual offline verification

```text
.venv\Scripts\python.exe -B -m pytest tests/test_supervisor_agent.py tests/test_shared_memory.py tests/test_framework_integration.py tests/test_native_diagnostic_agent.py -q
174 passed, 0 failed, 0 skipped (4.16 seconds)
```

There are 42 new Supervisor tests and 132 preserved regressions. Provider responses
are mocked while actual framework function execution and human-review workflows
run. One test exercises both native Supervisor and native Diagnostic framework
loops together. Other coverage includes different model-selected routes, all
quality/flag states, retry limits, failed/invalid handoffs, unavailable/malformed
maintenance, strict context protection, self-approval rejection, exact human
scope, stale tasks/results, cancellation including suppression, deadlines,
privacy and investigation/session isolation. Historical fixtures are read only.

The initial 36-test run found two test/contract issues: inferred tool argument
models ignored extra fields, and a privacy assertion confused the safe
`llm_interpretation_validated=False` marker with raw narrative. Tools now use
explicit strict schemas; privacy assertions inspect actual keys. All final
tests passed before the live cases. No validators were weakened.

## Actual live development observations

Exactly DEV01 and DEV02 were run once through the Supervisor, using frozen
manifest context/objectives, the configured Responses backend and the actual
native Diagnostic Agent. Evaluation-reference answers were not supplied. No
Maintenance test double was used and no reserved final scenario ran.

| Observation | DEV01 | DEV02 |
| --- | --- | --- |
| Supervisor route | diagnose -> finalize monitoring | diagnose -> request maintenance -> finalize unavailable |
| Outcome | `monitoring_recommended` | `maintenance_planning_unavailable` |
| Supervisor model requests / tool invocations | 2 / 2 | 3 / 3 |
| Native Diagnostic model requests / actual tools | 5 / 4 | 8 / 7 |
| Diagnostic attempts | 1 | 1 |
| Maintenance attempts / Maintenance model requests | 0 / 0 | 1 unavailable / 0 |
| Flags | none | comp3 |
| Structured checks | 97 passed, 0 failed | 121 passed, 0 failed |
| Handoff | ready, accepted into SharedMemory | ready, accepted into SharedMemory |
| Trusted context unchanged | passed | passed |
| Supervisor prompt / completion / total tokens | 7,222 / 32 / 7,254 | 14,497 / 45 / 14,542 |
| Diagnostic prompt / completion / total tokens | 23,707 / 781 / 24,488 | 44,288 / 1,134 / 45,422 |
| Overall wall-clock seconds | 30.625 | 18.563 |
| Native Diagnostic seconds | 28.766 | 15.266 |

DEV01's native Diagnostic selected quality, prediction, machine status and
baseline comparison. DEV02 selected quality, prediction, component signatures,
sensor trends, error history, baseline comparison and maintenance history.
DEV02's machine-status section remained explicitly unassessed. Its 121-check
result is a new development observation; it does not replace the earlier native
129-check DEV02 result. These two cases do not establish general reliability.

SharedMemory events recorded diagnosis start/acceptance and selected Supervisor
decisions. DEV02 additionally recorded Maintenance task start/failure before
finalization. All safety flags preserved mandatory human review, no machine
control, no action execution, no physical failure confirmation and no established
machine safety. No plan or approval was fabricated to make a three-agent claim.

Five new private files (per-case result and summary plus combined summary) are
preserved under the narrowly ignored directory:

`supervisor_agent/results/development/20261214_113600_UTC_af55ea84/`

No original Diagnostic source, model binary, dataset or historical evaluation
result was changed by the implementation. Only its README status is updated.

## Assignment status and remaining work

Microsoft Agent Framework execution, hierarchical model-selected delegation,
real tool calls, two native domain agents and executable tested components are
implemented. The requirement for **three distinct domain agents and a complete
fully agentic application remains pending** until the real Maintenance Agent is
integrated. The compatibility prototype's dummy roles are not counted as domain
agent completion. Code-origin compliance with assignments 2 and 3 remains an
author/provenance check; this milestone did not audit those assignments.

Minimal remaining work is to integrate the teammate's native Maintenance Agent
through the confirmed proposal contract, add `main.py` and authenticated human
review UI/host integration, then test the complete three-agent development paths.
Prepare the final course report and agent documentation table with honest scope
and provenance. Reserved final evaluation requires separate authorization. The
recorded verification preceded publication of this milestone.
