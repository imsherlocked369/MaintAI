# MaintAI agent communication contract

Phase 2, Step 1. Schema version **1.0**. The Maintenance Agent output contract
below is **provisional** and requires agreement with its implementer.

## Purpose and ownership

`orchestration.SharedMemory` is an application-controlled, in-process state
service. It neither runs agents nor decides which task to delegate. Future
trusted Supervisor application code owns those decisions. No Supervisor Agent,
Maintenance Agent, database, network service, or physical-action executor is
implemented here.

Each investigation has immutable trusted context and independent task state.
Only explicit service operations can change internal state. Updates are made
on a defensive candidate copy under one lock and committed only after all checks
succeed. Rejected calls leave state, revision and events unchanged. Snapshots,
exports, maintenance views and accepted payloads do not share mutable objects
with callers.

Agent/role strings are trace labels, **not authentication**. Do not expose this
service's mutation methods directly as LLM tools. In particular, only trusted
application code acting on an independently authenticated human decision may
call `record_human_decision`. A valid operator UUID is an identifier, not proof
that the caller is a human or is authorized.

## State model

`state.py` defines dataclasses for the investigation, immutable context/source
availability, diagnostic and maintenance tasks, Supervisor decisions/delegations,
human approval, final outcome, errors, payload references and events.

The exported envelope contains:

| Field | Meaning |
| --- | --- |
| `schema_version`, `investigation_id`, `created_at` | Version, generated UUID, UTC creation time |
| `context` | Immutable `machine_id`, normalized `simulation_time`, four source-availability flags |
| `revision` | Starts at zero; increases once per successful mutation |
| `operational_restrictions` | Decision support only; no automatic machine control or maintenance authorization; human approval required |
| `diagnostic` | Current task UUID/status, native result status, handoff status, validation summary, projected findings, safe error, optional opaque private-result UUID |
| `maintenance` | Current task UUID/status and diagnostic-task correlation, proposed plan, monotonically increasing plan revision, `not_validated` status, safe error |
| `supervisor` | Open/closed status, structured decisions and delegation records |
| `human_approval` | Request UUID/revision/scope, decision status, approved revision/scope, opaque operator UUID and UTC decision times |
| `outcome` | Open/finalized status, outcome code, application-generated structured summary |
| `events` | Structured communication/lifecycle trace |

Machine IDs are strictly positive integers, excluding booleans. Simulation time
accepts strings or datetime objects and uses the existing Diagnostic Agent's
`validate_request` normalization: timezone-naive, valid and exactly hourly.
The shared service does not check dataset existence or replay-period bounds;
the Diagnostic Gateway retains those runtime checks. Simulation time is never
treated as event wall-clock time.

Availability supports exactly `telemetry`, `errors`, `maintenance`, `metadata`.
Creation accepts partial mappings with omitted values defaulting to `True`.
Unknown keys and non-Boolean values are rejected. Diagnostic results must carry
the complete matching four-key mapping.

## Task lifecycle and retries

- Tasks start `not_requested`. Starting a task generates a new UUID and moves
  it directly to `running`.
- Successful invocation/receipt produces `finished`; recorded invocation errors
  produce `failed`. These are execution states, not diagnostic conclusions.
- Diagnostic native statuses are retained separately. A failure recorded for a
  raised invocation has no native status unless the controller supplies one.
- Only a current running diagnostic task can accept a result. A repeated,
  previous-attempt or cross-investigation task ID is rejected.
- Maintenance planning requires an accepted ready diagnostic handoff. Its
  current running or finished task can submit/replace a proposal. Each accepted
  proposal increments the plan revision, including identical resubmissions.
- A new diagnostic task clears current findings, invalidates the maintenance
  task/plan and approval, and makes old results stale. The plan revision counter
  survives retries. A new maintenance attempt also invalidates prior approval.
- Finalization requires no running tasks. Finalized investigations reject further
  mutations. Delegation records and communication events retain attempt IDs;
  the task objects contain only the latest attempt, not a full result archive.

## Diagnostic handoff acceptance

Use the existing agent through its canonical import:

```python
from diagnostic_agent.agents.diagnostic_agent import DiagnosticAgent
```

Acceptance starts at `result["supervisor_handoff"]["trusted_report"]`, not the
raw report. The service requires all of the following:

1. Agent identity `DiagnosticAgent`, result status `completed`, and outer report
   status `structured_facts_validated`.
2. Handoff status `ready` and `human_approval_required is True`.
3. Validation version `1.0`, status `valid`,
   `structured_facts_validated is True`,
   `llm_interpretation_validated is False`, positive consistent passed counts,
   and zero failed checks.
4. A dictionary trusted report with version `1.0`, matching agent identity,
   completed investigation status and `structured_facts_validated` report status.
5. Matching machine/time context in result, handoff and trusted report; matching
   complete source availability in result and trusted report. Times normalize
   before comparison.
6. Exact operational restrictions and diagnostic assessment safety assertions:
   no physical failure confirmation, established machine safety, or maintenance
   authorization, and mandatory human approval.
7. Well-formed nested findings, evidence references, usable source/configuration
   consistency and finite component scores/thresholds. Scores and thresholds
   must lie in `[0, 1]`; flags must agree with `score >= threshold`.

The projection does **not** call the existing diagnostic validator on the
stripped report. That validator expects the original report/private evidence.
Validation stamps are trusted application assertions, not cryptographic proof.
Feed results directly from the trusted invocation boundary, not arbitrary agent
messages asserting `validation.status = valid`.

The native Diagnostic Agent result contains no investigation/task UUID. The
controller must retain the task ID assigned to the actual invocation and pass
that ID when recording its result. Relabeling an old result as a new task cannot
be detected cryptographically by this in-process contract.

### Projected findings

Every nested dictionary uses an explicit allowlist. Successful evidence IDs are
checked against their corresponding tool and qualified with investigation and
diagnostic task UUIDs. Unknown extra fields are discarded; malformed required
fields, unsafe assertions and inconsistent references are rejected atomically.

Retained sections:

- Data quality, source availability/usability/status codes, eligible/recommended
  configurations, prediction permission and screening-only status.
- All four component model scores, decision thresholds, threshold decisions,
  flags, 24-hour horizon and `uncalibrated_random_forest_score` identity.
- Selected machine readings/metadata; numeric sensor trends; categorical error
  counts/frequency comparisons; historical replacement summaries.
- Explicit historical baseline windows, coverage and sensor comparison fields.
- Training-derived component signature statistics and associated identifiers.
- Qualified supporting evidence references, safe evidence index entries,
  deterministic assessment and operational restrictions.

Free-form limitations/messages from input are not forwarded. They are replaced
with fixed application-controlled limitations covering uncalibrated scores,
unconfirmed diagnoses, unverified units/operating limits, noncausal associations,
historical replacement intervals, structured-only validation and human review.

Never retained: raw investigation, original request, diagnostic narrative,
`llm_interpretation`, prompts, raw evidence, tool arguments, exception messages,
execution history, detailed validator checks, future failure labels or arbitrary
fields inside source checks/baseline results. Failed tool arguments are omitted
even when the overall handoff is ready.

`not_assessed` sections remain explicitly unavailable. Prediction-blocked and
screening-only findings are preserved; readiness does not mean prediction
succeeded or that maintenance is authorized. A lack of model flags does not
establish machine health.

## Maintenance input

`maintenance_input(id)` returns a defensive dictionary:

```json
{
  "schema_version": "1.0",
  "investigation_id": "11111111-1111-4111-8111-111111111111",
  "diagnostic_task_id": "22222222-2222-4222-8222-222222222222",
  "revision": 2,
  "context": {
    "machine_id": 11,
    "simulation_time": "2015-12-15 14:00:00",
    "source_availability": {
      "telemetry": true, "errors": true,
      "maintenance": true, "metadata": true
    }
  },
  "validated_findings": {}
}
```

The example omits the detailed findings for brevity; an actual view contains all
projected sections above. It excludes private-result references, error details,
validator check logs and LLM operational metadata. Full application snapshots
are not agent input views. UUIDs in these examples are illustrative: use values
from the current investigation/task, never hardcode them.

Section `evidence_refs`, observation `evidence_ref` and safe evidence-index
entries use this exact reference structure:

```json
{
  "investigation_id": "11111111-1111-4111-8111-111111111111",
  "diagnostic_task_id": "22222222-2222-4222-8222-222222222222",
  "evidence_id": "E002"
}
```

`E001` can recur on a retry. The full triple, not `E001` alone, identifies evidence.

## Provisional Maintenance output — teammate agreement required

The current proposal schema permits only `actions`; every action must have
exactly these fields:

```json
{
  "actions": [{
    "action_id": "A001",
    "component": "comp3",
    "action": "inspect",
    "priority": "high",
    "evidence_refs": [{
      "investigation_id": "11111111-1111-4111-8111-111111111111",
      "diagnostic_task_id": "22222222-2222-4222-8222-222222222222",
      "evidence_id": "E002"
    }]
  }]
}
```

- Nonempty actions; unique IDs matching `A` followed by at least three digits.
- Component: `machine`, `comp1`, `comp2`, `comp3`, `comp4`.
- Action: `inspect`, `collect_data`, `review`, `monitor`, `repair`, `replace`.
- Priority: `low`, `medium`, `high`.
- Each action references successful evidence from the current diagnostic task.
- Unknown fields, unrestricted plan prose and agent-provided approval fields
  are rejected. Extensions require an explicit contract update.

Acceptance checks structure/correlation only. `validation_status` remains
`not_validated`: a proposal is not an expert-validated plan or an executable
instruction. The Supervisor must decide how screening/blocked findings constrain
planning. No planning policy or Maintenance Agent is implemented here.

## Approval, events and outcomes

Approval requests bind the investigation, exact current plan revision and a
nonempty explicit subset of action IDs. A recorded decision must match that
request's scope exactly; it cannot silently widen the requested action scope.
To review a different scope, make a new request. Stale revisions are rejected.
An approved operator subject is an opaque UUID supplied by the authenticated
application. Approval never changes operational restrictions or marks a plan
validated. New diagnosis, maintenance attempt or replacement plan clears prior
approval and records invalidation.

Events contain UUID, investigation ID, UTC timestamp, sender, recipient, task ID,
event type, typed payload references and state revision. Multiple lifecycle
events from one operation can share a revision. The public event API permits
only `handoff_sent`, `result_received`, `review_requested`; approval/lifecycle
events are emitted by the corresponding controlled operations. A spoofed actor
label cannot transition approval state.

Supervisor decisions use coded values: `delegate_diagnostic`,
`delegate_maintenance`, `request_more_data`, `request_human_review`, `hold`,
`close`. Reason codes: `initial_assessment`, `flagged_component`, `data_quality`,
`screening_only`, `prediction_blocked`, `human_review`, `retry`, `task_failed`,
`complete`. Recording a decision does not itself run or delegate an agent.

Final outcome codes: `review_required`, `plan_approved`, `plan_rejected`,
`no_action`, `blocked`, `cancelled`. Approval/rejection outcomes require the
corresponding human decision. `no_action` requires an assessed nonscreening
prediction with no flags; it still does not declare physical safety. The final
structured summary always records `actions_executed = false` and
`machine_safety_established = false`.

## Public service API

All methods below belong to `SharedMemory`. IDs are strings; mutation methods
return `None` unless another return is stated. Full signatures are type annotated
in `shared_memory.py`.

```python
create_investigation(machine_id, simulation_time, source_availability=None) -> str
get_snapshot(investigation_id) -> InvestigationState
export_snapshot(investigation_id) -> dict
start_diagnostic_task(investigation_id) -> str
record_diagnostic_result(investigation_id, task_id, result, private_result_ref=None)
record_diagnostic_failure(investigation_id, task_id, error, result_status=None)
maintenance_input(investigation_id) -> dict
start_maintenance_task(investigation_id) -> str
record_maintenance_plan(investigation_id, task_id, plan) -> int
record_maintenance_failure(investigation_id, task_id, error)
record_supervisor_decision(investigation_id, decision, reason_code, task_id=None) -> str
record_event(investigation_id, sender, recipient, event_type, task_id=None,
             payload_refs=()) -> str
request_human_approval(investigation_id, plan_revision, action_scope)
record_human_decision(investigation_id, plan_revision, action_scope,
                      approved, approved_by)
finalize_investigation(investigation_id, outcome_code)
```

`private_result_ref`, when present, must be an opaque UUID. Store the raw result
in a separate application-private store; never pass it to the shared service as
state, a path, an event payload or a Maintenance input.

Custom structured event references use
`from orchestration.state import PayloadReference`; arbitrary dictionaries or
message strings are not accepted as event payloads.

## Minimal future integration example

Illustrative only; the offline tests do not invoke the LLM:

```python
from orchestration import ContractError, SharedMemory
from diagnostic_agent.agents.diagnostic_agent import DiagnosticAgent

memory = SharedMemory()
iid = memory.create_investigation(11, "2015-12-15 14:00:00")
task = memory.start_diagnostic_task(iid)
context = memory.get_snapshot(iid).context
try:
    raw = DiagnosticAgent(verbose=False).investigate(
        machine_id=context.machine_id,
        simulation_time=context.simulation_time,
    )
    memory.record_diagnostic_result(iid, task, raw)
except Exception as error:
    # Keeps only error class/code, never its message or the raw result.
    memory.record_diagnostic_failure(iid, task, error)
else:
    safe_input = memory.maintenance_input(iid)
    # Future controller may delegate planning; no agent is run by SharedMemory.
    maintenance_task = memory.start_maintenance_task(iid)
```

When using nondefault availability, pass the immutable context's full availability
mapping to `investigate` as well. After a planning result, record its proposal,
request approval for explicit action IDs/revision, authenticate the human outside
this service, record the decision, and finalize a decision-support outcome.

## Error, persistence and validation limits

Malformed/context-mismatched/unsafe/stale results raise `ContractError` containing
a fixed application code. Unknown investigations raise `KeyError`. A rejected
result does not silently finish the task: trusted controller code may explicitly
call the failure operation, preserving any known native result status separately.
Stored failure summaries contain only a controlled code and exception class.

Persistence is not implemented and is therefore disabled. `export_snapshot`
returns JSON primitives without raw diagnostic material, hidden evaluation
references, messages or credentials. If a future caller persists exports, use
a dedicated ignored local directory and an explicit retention/access policy;
do not overwrite historical evaluation outputs. The service itself writes no files.

This is not a security sandbox, human identity provider, semantic plan validator,
distributed transaction service, durable event store or evidence authenticity
mechanism. Its typed structural checks cannot prove the truth of an externally
fabricated handoff. Trusted application ownership and private per-agent views
remain essential. Do not hand full application snapshots to an LLM.

Run the deterministic offline suite in the existing maintai environment:

```cmd
python -B -m pytest tests/test_shared_memory.py -v
```
