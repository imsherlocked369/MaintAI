# Maintenance agent

This folder contains the MaintAI Maintenance agent, along with its tools, data, and test cases. The Supervisor sends the agent the Diagnostic agent's validated findings, and the agent proposes a maintenance plan for the flagged parts, such as replacing comp3 or inspecting it first. The agent also selects an engineer and a time slot that ends within 24 hours of the prediction, and saves them as a work-order draft. A human approves or rejects the plan, and the agent does not carry out any maintenance itself.

The agent is built with the Microsoft Agent Framework and uses Gemma 4 31B on Lehmus AI. Each machine has four parts, comp1 to comp4, which are called components in the contract.

## Files

The table below summarizes the main files:

| File | Content |
|---|---|
| `agents/maintenance.py` | Maintenance agent with its instructions, the checks before and after the model, and `plan_maintenance(view)` for the Supervisor |
| `tools/maintenance.py` | 7 tools and the work-order database, with a self-check |
| `data/engineers.csv` | 4 engineers, 3 in 8-hour shifts and 1 on call at any hour (made up) |
| `data/procedures.json` | Error codes of each part (from the dataset) and the steps to inspect or replace a part (made up) |
| `data/raw/PdM_maint.csv` | Part replacements of 100 machines from the Microsoft Azure Predictive Maintenance dataset (source and licence in `data/raw/README.md`) |
| `tests/run_cases.py` | 9 test cases built from stored Diagnostic runs |
| `tests/check_lehmus.py` | Check that a framework agent can call a tool through Lehmus AI |
| `test_results/` | Summary and logs of the 27 test runs in [Test results](#test-results), and the Supervisor check in `supervisor_check/` |
| `.env.example` | Format of the key file |
| `results/` | Run logs, the work-order database, and the test databases (not in Git, created on the first run) |

## Setup

The agent uses the same Python environment as the rest of MaintAI. Python 3.11 or newer is required, and the tests of this agent were run with Python 3.12 on Linux. The packages can be installed from the repository root with:

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r diagnostic_agent/requirements.txt -r requirements-framework.txt
```

The agent reads only its own key file. Copy `maintenance_agent/.env.example` to `maintenance_agent/.env` and add the Lehmus API key as `LEHMUS_API_KEY`. The Supervisor and the Diagnostic agent read `diagnostic_agent/.env`, so the whole system needs both files. The model can only be accessed from the university network or via the VPN. `check_lehmus` is a quick way to check the key and the connection before running the test cases.

## How to run

All commands are run from the repository root. The first one needs no API key, since it only checks the tools:

```bash
python maintenance_agent/tools/maintenance.py                      # self-check of the tools, ends with 'self-check passed'
python -m maintenance_agent.tests.check_lehmus                     # one tool call through Lehmus AI
python -m maintenance_agent.tests.run_cases                        # the 9 test cases, once each
python -m maintenance_agent.tests.run_cases --case 3 --repeat 3    # one case, three times
```

A test case takes about 20 seconds, or 5 to 8 seconds when no work order is made (cases 4 and 7). When a request to Lehmus AI stalls, it is sent again after 60 seconds, and the case takes 74 to 87 seconds. Cases 9a and 9b take no time, since the code answers them without the model. Each run is logged in `maintenance_agent/results/runs/`, and `run_cases` also saves a summary of all cases in `maintenance_agent/results/test_runs/`. The other options can be checked with `--help`.

The Supervisor calls the agent through `plan_maintenance`:

```python
from maintenance_agent.agents.maintenance import plan_maintenance
from supervisor_agent import SupervisorAgent

supervisor = SupervisorAgent(maintenance_invoker=plan_maintenance)
```

The async function receives the view from `SharedMemory.maintenance_input` and returns the proposal. The work orders are saved in `maintenance_agent/results/work_orders.db` and kept between runs, so the agent also sees the open orders of earlier cases. For a separate database, for example one per evaluation run, `functools.partial(plan_maintenance, db_path=...)` can be passed as the invoker. After the human decision, `record_decision(work_order_ids, approved)` sets the work orders to approved or cancelled, and a cancelled order no longer blocks the engineer and the part. The connection with the Supervisor was tested on DEV02, with the Diagnostic agent's stored result in place of a live run. The Supervisor recorded the plan, paused for the human approval, and finished with the outcome `maintenance_plan_approved` (see `test_results/supervisor_check/`).

## Design

### Flow

```
Supervisor
   │ view from SharedMemory.maintenance_input
   ▼
guard (code) ───── nothing flagged, or no usable prediction ─────► monitor or review
   │
   ▼
agent (Gemma 4 31B) ◄────► 7 tools ◄────► results/work_orders.db
   │ submit_answer
   ▼
check_answer (code)
   │ proposal
   ▼
Supervisor ──► Shared Memory ──► human approves or rejects
```

The Supervisor calls `plan_maintenance(view)` with the view from `SharedMemory.maintenance_input`. The code first checks whether the model is needed at all. When nothing is flagged, the proposal is to monitor the machine. When the prediction was not assessed, was only a screening, or was not allowed by the data quality check, the proposal is a review of the machine with high priority. Otherwise, the agent gets a short summary of the case and plans with its tools. For DEV02, a stored development run of the Diagnostic agent on machine 11, the summary was:

```
Machine 11. Now: 2015-12-15 14:00. Deadline: 2015-12-16 14:00.
Flagged parts: comp3. Not flagged: comp1, comp2, comp4.
Recent error codes (last 24 hours): error4 x1, rising.
```

The agent ends by calling `submit_answer`, and the code checks the answer before turning it into the proposal. The Supervisor then saves the proposal in Shared Memory, where a human approves or rejects it.

### Who decides what

The table below shows which parts are decided by the agent and which by the code:

| Decision | Made by |
|---|---|
| Whether the model is needed at all | Code |
| Inspect or replace | Agent |
| Engineer and start time | Agent |
| Plan, already open, or escalate | Agent |
| Reason and one alternative | Agent |
| End time of the job (1 hour per part to inspect, 2 hours to replace) | Code |
| Priority | Code |
| Problems and warnings of a plan | Code |
| Format of the proposal and the evidence references | Code |

The priority is set by the code, since the same facts should always give the same priority. A call-out of the on-call engineer is high, an inspection of a new part or of a part that the errors do not point to is low, and everything else is medium. The Diagnostic agent's risk scores are not used, since they are not calibrated and each part has its own threshold.

The recommended plan is read from the saved work order, not from the agent's text, and the alternative is checked again and dropped if it does not pass. When the agent gives no answer after one reminder, or takes longer than 170 seconds, the proposal is a review of the machine by a human.

### Tools

The agent has seven tools, and the machine and the time come from the case, not from the agent. Hence, the agent cannot look at another machine or past the time of the prediction.

| Tool | What it does |
|---|---|
| `get_inspection_procedure` | Parts that the error codes point to, and the steps to inspect or replace a part |
| `get_maintenance_history` | Days since each part of the machine was last replaced |
| `get_existing_work_orders` | Open work orders of the machine |
| `get_available_engineers` | Free hours of each engineer before the deadline |
| `check_schedule` | Checks a plan without saving it |
| `create_work_order_draft` | Checks a plan again and saves it as a draft with its priority |
| `submit_answer` | Final answer (plan, already open, or escalate) with an optional alternative |

A plan has a problem when it does not start on the hour, starts before the current time, ends after the deadline, falls outside the engineer's shift, overlaps another booking of the engineer, or includes a part that already has an open work order. A problem blocks the plan, and the agent has to change it. A warning, on the other hand, does not block the plan, but the agent has to explain it in the reason. There are two warnings, for replacing a part that is less than 30 days old and for a call-out of the on-call engineer.

The tools refuse after 12 calls, except `submit_answer`, so the agent can always finish. In the tests, a run needed 5 or 8 calls. The tools run one at a time, since they share one SQLite connection. Moreover, the maintenance history only counts replacements before the time of the prediction, because in the dataset 743 of 761 failures are recorded together with their replacement.

### Rules from the data

Two guidelines in the agent's instructions come from the dataset. The error codes point to one part each (error1 to comp1, error2 and error3 to comp2, error4 to comp3, and error5 to comp4). The mapping was found on the failures from January to June 2015 and then checked on July to December, where the errors in the 24 hours before a failure named the failed part in all 325 single-part failures. The agent replaces a flagged part when the errors point to it and inspects it otherwise. In addition, parts replaced less than 30 days earlier were 48% of the parts in use, but had only 13 of 761 failures. Therefore, a flag on such a part is treated as a possible false alarm, and the part is inspected first.

### Output

The proposal follows the format in the [agent communication contract](../docs/agent_communication_contract.md). For DEV02, it was:

```json
{"actions": [{"action_id": "A001", "component": "comp3", "action": "replace", "priority": "medium",
              "evidence_refs": [{"investigation_id": "af610c94-…", "diagnostic_task_id": "11da0cf3-…",
                                 "evidence_id": "E002"}, …]}]}
```

The evidence references (E002, E006, and E008 for DEV02) point to the Diagnostic agent's findings on the prediction, the error history, and the maintenance history, so a human can check what the plan is based on. When a work order is already open, the proposal is to monitor each flagged part (low), and when the agent escalates, it is a review of the machine (high).

The contract has no fields for the engineer, the time, the reason, or the warnings, and unknown fields are rejected. Therefore, these are kept in the work-order database and in the run log for now. The alternative is also left out, since the contract cannot mark an action as an alternative, and it would look like a second job.

## Data

Only the maintenance records are taken from the dataset. `data/raw/PdM_maint.csv` is the unchanged file from the Microsoft Azure Predictive Maintenance dataset, with the part replacements of 100 simulated machines from June 2014 to January 2016. The files are in [Microsoft's repository](https://github.com/microsoft/sqlworkshops/tree/master/SQLServerAndAzureMachineLearning/ML%20Services%20for%20SQL%20Server/data), and its README puts the content under the Creative Commons Attribution 4.0 licence (CC BY 4.0).

The dataset has no engineers or procedures, so the engineers and the steps of the procedures are made up:

- `data/engineers.csv` has three engineers in 8-hour shifts (E1 06–14, E2 14–22, and E3 22–06) and E4 on call at any hour. The shifts are the same every day, since the failures are spread evenly over the week (93 to 123 per weekday). Every engineer can work on every part.
- `data/procedures.json` has the error codes of each part, as in [Rules from the data](#rules-from-the-data), and the steps to inspect (1 hour) or replace (2 hours) a part.

Spare parts are left out, so a replacement never waits for a part.

## Test results

The test cases are built from the Diagnostic agent's stored runs. DEV02 is a development run, and S01, S03, and S07 are runs of its evaluation scenarios, which are used here only as input. The runs are loaded into Shared Memory, so its checks run on them as well. Some cases change the flagged parts or the error codes of DEV02, or add bookings of engineers before the run. Each case was run three times, and every proposal was then checked with `record_maintenance_plan`, which applies the contract. The summary and the log of each run are in `test_results/`.

| Case | Situation | Expected | Result in all 3 runs |
|---|---|---|---|
| 1 | DEV02 as it is (comp3 flagged, error4) | replace comp3 | replace comp3, E2 at 14:00 (15:00 in one run), medium |
| 2 | comp1 flagged and replaced 14 days earlier, error1 | inspect comp1 | inspect comp1, E2 at 14:00, low |
| 3 | E2 booked for the whole shift | a plan for comp3 | replace comp3, E3 at 22:00, medium |
| 4 | Work order already open for comp3 | already open | already open, work order 1 |
| 6 | 2 flagged parts (S03: comp1 and comp4) | a plan for comp1 and comp4 | replace comp1 and comp4, E3 at 02:00 (E1 at 06:00 in one run), medium |
| 7 | All engineers booked until the deadline | escalate | escalate |
| 8 | comp3 flagged, but error1 points to comp1 | inspect comp3 | inspect comp3, E2 at 15:00, low |
| 9a | Nothing flagged (S01) | monitor, without the model | monitor the machine |
| 9b | Prediction not assessed (S07) | review, without the model | review the machine |

Case 5, where a human rejects a plan with a reason, was dropped, since the human's decision in Shared Memory has no field for a reason.

All 27 runs passed, and the contract accepted every proposal. The action, the parts, and the answer were the same in all three runs of each case. Only the engineer or the start time changed in 2 of the 21 runs with the model, and both plans passed the checks. A run with the model took 5 to 21 seconds. In 6 of the 21 runs, one request to Lehmus AI stalled and was sent again after 60 seconds, and the run took 74 to 87 seconds.

The alternatives, which are only in the run log, changed more between runs. In case 2, two runs gave replacing comp1 as the alternative, and the code added the warning that comp1 was replaced only 14 days ago.

However, three runs per case are few, and the cases are small. Moreover, the agent called the tools in the same order in every run with the model, which is the order suggested in its instructions (8 calls for a plan, and 5 in cases 4 and 7, where no work order was made). Hence, the agent's own choices show in the answers, such as inspecting a new part or waiting for the next shift instead of a call-out, not in the order of the tool calls.

## Limitations

- The engineers and the steps of the procedures are made up, and spare parts are left out. Hence, the plans show how the agent works, not how a real factory would plan its maintenance.
- The agent has been run with the Supervisor only once, on DEV02 with the Diagnostic agent's stored result, so a run of all three agents is still missing.
- The Supervisor does not call `record_decision` yet, since the proposal has no work-order ID until the contract is extended. Until then, the draft of a rejected plan still blocks the engineer and the part until its time slot has passed.
- After a rejection, the agent does not get the human's reason, since the decision has no field for it, so a new plan cannot take it into account.
- Jobs start on the hour, like the times in the dataset, and take a fixed time per part.
- The tests cover 9 cases with three runs each, and only Gemma 4 31B was used. Another model may follow the instructions differently.
- In 6 of the 21 test runs with the model, a request to Lehmus AI stalled. One retry was enough in the tests, but a run ends with an error when the retry also stalls.

## AI assistance

AI-assisted development was used for this agent, and its contribution will be disclosed in the final submission, as required in the course.
