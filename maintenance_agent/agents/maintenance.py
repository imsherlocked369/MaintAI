"""Maintenance agent of MaintAI: turns the Diagnostic agent's validated findings into a maintenance proposal.
The Supervisor calls plan_maintenance(view) with the view from SharedMemory.maintenance_input.
Example: python -m maintenance_agent.agents.maintenance --view dev02_view.json
"""
import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from agent_framework import Agent
from agent_framework.openai import OpenAIChatClient
from dotenv import load_dotenv
from openai import AsyncOpenAI

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR.parent))  # so the maintenance_agent package is found from any folder
from maintenance_agent.tools.maintenance import HORIZON_HOURS, MaintenanceTools, open_db, update_work_orders

################ Parameters ################

REQUEST_TIMEOUT = 60  # seconds per model request, since the server sometimes stalls
TOTAL_TIMEOUT = 170  # seconds per proposal; the Supervisor waits at most 190
RESULTS_DIR = AGENT_DIR / 'results'
DB_PATH = RESULTS_DIR / 'work_orders.db'
RUNS_DIR = RESULTS_DIR / 'runs'
TASK = 'Plan the maintenance for this case.'
REMINDER = 'You have not submitted an answer yet. Call submit_answer now. Do not write the answer as text.'

INSTRUCTION = """You are the Maintenance agent of MaintAI, a decision-support system for the maintenance of industrial machines. The Diagnostic agent has flagged one or more parts of a machine as likely to fail within 24 hours. Your job is to propose a maintenance plan and one alternative. A maintenance engineer reads your proposal and approves or rejects it, so every fact in it has to be right. You never control machines and you never approve your own plans.

The case:
{summary}

A good order of work (skip or repeat a step when the results call for it):
1. Call get_inspection_procedure with the recent error codes, and compare the parts they point to with the flagged parts.
2. Call get_maintenance_history and get_existing_work_orders.
3. Call get_available_engineers to see who is free before the deadline.
4. Choose the recommended plan, check it with check_schedule and save it as a work order with create_work_order_draft.
5. Choose one alternative plan, for example an inspection instead of a replacement, or another engineer or time, and check it with check_schedule. Do not save the alternative.
6. Call submit_answer.

Guidelines:
- Plan only for the flagged parts. If the errors point to another part, mention it in the reason.
- Replace a flagged part when it is older than 30 days and the errors point to the same part.
- Inspect when the errors point to a different part or there are no errors, because the flag is then less certain. Say so in the reason.
- When there is no time for a replacement, inspect now and recommend a replacement later.
- A part replaced less than 30 days ago rarely fails, so the alert may be wrong. Inspect it rather than replace it, and say so in the reason.
- When the engineer on duty is busy, wait for the next shift if it still starts in time. Call in the on-call engineer only when waiting would be too late, because a call-out is expensive.
- When a work order is already open for a flagged part, do not plan a second one. Submit already_open with the work order's id in the message.
- When no engineer is free before the deadline, the on-call engineer included, submit escalate and explain why in the message.
- When guidelines conflict, choose the option that needs less certainty: inspect rather than replace, and escalate rather than guess.

Rules:
- Take every fact from your tools or the case. Never guess a number, time or engineer, because the engineer acts on your proposal.
- When check_schedule or create_work_order_draft reports problems, change the plan and try again.
- A warning does not block a plan, but your reason has to explain why the plan is still the right choice.
- Tool calls are limited, so do not repeat a call whose result you already have.
- Write each reason in plain words, in one or two sentences.
- Finish by calling submit_answer once. Do not write your answer as text."""

################ Reading the view ################

def evidence_refs(section):
    return [dict(ref) for ref in section.get('evidence_refs', [])]


def unique_refs(ref_list):
    """Drops repeated references, which are identified by all three ids together."""
    seen_set, unique_list = set(), []
    for ref in ref_list:
        key = (ref['investigation_id'], ref['diagnostic_task_id'], ref['evidence_id'])
        if key not in seen_set:
            seen_set.add(key)
            unique_list.append(ref)
    return unique_list


def make_action(number, component, action, priority, ref_list):
    """One action in the format of the agent communication contract."""
    return {'action_id': f'A{number:03d}', 'component': component, 'action': action, 'priority': priority,
            'evidence_refs': ref_list}


def guard(view):
    """A proposal without the LLM when there is nothing to plan, or None when the agent has to run."""
    findings = view['validated_findings']
    prediction = findings.get('prediction', {})
    data_quality = findings.get('data_quality', {})
    ref_list = evidence_refs(prediction) or evidence_refs(data_quality)
    if (prediction.get('status') != 'assessed' or prediction.get('screening_only')
            or data_quality.get('prediction_allowed') is False):
        return {'actions': [make_action(1, 'machine', 'review', 'high', ref_list)]}
    if not prediction.get('flagged_components'):
        return {'actions': [make_action(1, 'machine', 'monitor', 'low', ref_list)]}
    return None


def summarize_view(view):
    """The case for the toolbox, a short summary for the prompt and the evidence references."""
    findings = view['validated_findings']
    prediction = findings.get('prediction', {})
    flagged_list = sorted(prediction.get('flagged_components', []))
    other_list = sorted(set(prediction.get('component_results', {})) - set(flagged_list))

    ## Error counts: the Diagnostic agent may look at several windows, so the largest count per code is kept
    error_counts, hours_list, rising = {}, [], False
    for observation in findings.get('error_history', {}).get('observations', []):
        for code, count in observation.get('error_counts', {}).items():
            error_counts[code] = max(error_counts.get(code, 0), count)
        hours_list.append(observation.get('lookback_hours') or 0)
        rising = rising or observation.get('frequency_comparison', {}).get('trend_direction') == 'increasing'

    as_of = datetime.fromisoformat(view['context']['simulation_time'])  # the view has seconds, the tools do not
    case = {'case_id': view['investigation_id'], 'machine_id': view['context']['machine_id'],
            'as_of': f'{as_of:%Y-%m-%d %H:%M}', 'flagged_parts': flagged_list, 'error_counts': error_counts}
    if error_counts:
        count_text = ', '.join(f'{code} x{count}' for code, count in sorted(error_counts.items()))
        error_line = f'Recent error codes (last {max(hours_list)} hours): {count_text}{", rising" if rising else ""}.'
    else:
        error_line = 'Recent error codes: none recorded.'
    summary = '\n'.join([
        f'Machine {case["machine_id"]}. Now: {case["as_of"]}. '
        f'Deadline: {as_of + timedelta(hours=HORIZON_HOURS):%Y-%m-%d %H:%M}.',
        f'Flagged parts: {", ".join(flagged_list)}. Not flagged: {", ".join(other_list) or "none"}.',
        error_line])
    ref_dic = {name: evidence_refs(findings.get(name, {}))
               for name in ('data_quality', 'prediction', 'error_history', 'maintenance_history')}
    return case, summary, ref_dic

################ Running the agent ################

def make_client():
    load_dotenv(AGENT_DIR / '.env', override=True)
    missing_list = [name for name in ('LEHMUS_API_KEY', 'LEHMUS_BASE_URL', 'LEHMUS_MODEL') if not os.getenv(name)]
    if missing_list:
        raise RuntimeError(f'missing in maintenance_agent/.env: {", ".join(missing_list)}')
    # one retry, since about 1 in 8 requests stalled in the tests and a retry usually worked
    sdk = AsyncOpenAI(api_key=os.environ['LEHMUS_API_KEY'], base_url=os.environ['LEHMUS_BASE_URL'],
                      timeout=REQUEST_TIMEOUT, max_retries=1)
    client = OpenAIChatClient(async_client=sdk, model=os.environ['LEHMUS_MODEL'])
    # one tool at a time, in the model's order, since the tools share one SQLite connection
    client.function_invocation_configuration['allow_concurrent_invocation'] = False
    return client, sdk


async def run_agent(tools, summary):
    client, sdk = make_client()
    try:
        # store off: Lehmus does not support previous_response_id, so the whole conversation is sent each time
        agent = Agent(client=client, instructions=INSTRUCTION.format(summary=summary), tools=tools.tool_list(),
                      default_options={'store': False})
        session = agent.create_session()
        await agent.run(TASK, session=session)
        if tools.answer is None:  # one reminder, then the answer counts as missing
            await agent.run(REMINDER, session=session)
    finally:
        await sdk.close()
    return tools.answer

################ Checking the answer ################

def check_answer(answer, tools):
    """Checks the submitted answer against the work-order table and the schedule, so nothing made up passes."""
    if answer is None:
        return {'status': 'escalate', 'message': 'the agent did not submit an answer', 'notes': ['no answer']}
    checked = {'status': answer['status'], 'reason': answer['reason'], 'message': answer['message'], 'notes': []}
    if answer['status'] != 'plan':
        return checked

    ## The recommended plan is the saved work order, not the agent's words
    row = tools.db.execute('SELECT case_id, parts, action, engineer, start, end, priority FROM work_orders WHERE id = ?',
                           (answer['draft_id'],)).fetchone()
    if row is None or row[0] != tools.case_id:
        return {'status': 'escalate', 'message': 'the plan was not saved as a work order',
                'notes': [f'draft {answer["draft_id"]} is not a work order of this case']}
    warning_list = next((call['result'].get('warnings', []) for call in tools.call_list
                         if call['tool'] == 'create_work_order_draft' and call['result'].get('draft_id') == answer['draft_id']), [])
    checked['recommended'] = {'draft_id': answer['draft_id'], 'action': row[2], 'parts': row[1].split(),
                              'engineer': row[3], 'start': row[4], 'end': row[5], 'priority': row[6],
                              'warnings': warning_list}
    if not set(row[1].split()) <= set(tools.case['flagged_parts']):
        checked['notes'].append('the plan includes a part that is not flagged')
    # other drafts of this case were tried and not chosen, so they stop blocking engineers and parts
    tools.db.execute("UPDATE work_orders SET status = 'replaced' WHERE case_id = ? AND id != ? AND status = 'draft'",
                     (tools.case_id, answer['draft_id']))
    tools.db.commit()

    ## The alternative is checked again, and dropped if it does not pass
    alternative = [answer[name] for name in ('alt_action', 'alt_parts', 'alt_engineer', 'alt_start')]
    if all(alternative):
        check = tools.check_plan(*alternative)
        if check['ok']:
            checked['alternative'] = {'action': alternative[0], 'parts': alternative[1], 'engineer': alternative[2],
                                      'start': alternative[3], 'end': check['end'], 'reason': answer['alt_reason'],
                                      'priority': tools.priority_for(*alternative[:3]), 'warnings': check['warnings']}
        else:
            checked['notes'].append('alternative dropped: ' + '; '.join(check['problems']))
    elif any(alternative):
        checked['notes'].append('alternative dropped: some of its fields are missing')
    return checked

################ Converting to the contract ################

def to_proposal(checked, case, ref_dic):
    """The proposal in the format of docs/agent_communication_contract.md; priorities and references come from code."""
    base_list = ref_dic['prediction'] or ref_dic['data_quality']
    action_list = []

    def add(component, action, priority, ref_list):
        action_list.append(make_action(len(action_list) + 1, component, action, priority, unique_refs(ref_list)))

    if checked['status'] == 'plan':
        # only the recommended plan, since the contract cannot mark an action as an alternative and the human
        # approves a set of actions together; the alternative stays in the run log
        plan_refs = base_list + ref_dic['error_history'] + ref_dic['maintenance_history']
        for part in checked['recommended']['parts']:
            add(part, checked['recommended']['action'], checked['recommended']['priority'], plan_refs)
    elif checked['status'] == 'already_open':
        for part in case['flagged_parts']:
            add(part, 'monitor', 'low', base_list)
    else:
        add('machine', 'review', 'high', base_list)
    return {'actions': action_list}

################ Entry point ################

def error_types(error):
    """The types of an error and its causes, e.g. 'ChatClientException < APITimeoutError'; no messages, so no key."""
    type_list = []
    while error is not None and len(type_list) < 6:
        type_list.append(type(error).__name__)
        error = error.__cause__ or error.__context__
    return ' < '.join(type_list)


def save_log(log_dic):
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f'{log_dic["investigation_id"]}_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
    with open(path, 'w') as file:
        json.dump(log_dic, file, indent=1, default=str)
    return path


async def run_case(view, db_path=DB_PATH):
    """Plans one case and returns the proposal and the run log."""
    start_time = time.perf_counter()
    log_dic = {'investigation_id': view['investigation_id'], 'diagnostic_task_id': view['diagnostic_task_id'],
               'machine_id': view['context']['machine_id'], 'simulation_time': view['context']['simulation_time']}
    try:
        proposal = guard(view)
        log_dic['guard'] = proposal is not None
        if proposal is None:
            case, summary, ref_dic = summarize_view(view)
            if db_path != ':memory:':
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            tools = MaintenanceTools(case, open_db(db_path))
            log_dic.update(summary=summary, tool_calls=tools.call_list)
            try:
                answer = await asyncio.wait_for(run_agent(tools, summary), TOTAL_TIMEOUT)
            except TimeoutError:
                answer = None
                log_dic['timeout'] = True
            checked = check_answer(answer, tools)
            proposal = to_proposal(checked, case, ref_dic)
            log_dic.update(model=os.getenv('LEHMUS_MODEL'), answer=answer, checked=checked)
        log_dic['proposal'] = proposal
        return proposal, log_dic
    except Exception as error:
        log_dic['error'] = error_types(error)
        raise
    finally:
        log_dic['seconds'] = round(time.perf_counter() - start_time, 1)
        log_dic['log_file'] = str(save_log(log_dic))


async def plan_maintenance(view, db_path=DB_PATH):
    """The Supervisor's maintenance_invoker: a maintenance_input view in, a contract proposal out.
    For a fresh database per run, pass functools.partial(plan_maintenance, db_path=...)."""
    proposal, _ = await run_case(view, db_path)
    return proposal


def record_decision(work_order_ids, approved, db_path=DB_PATH):
    """Called by the Supervisor after the human decision, so the work orders follow it."""
    db = open_db(db_path)
    try:
        return update_work_orders(db, work_order_ids, approved)
    finally:
        db.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Runs the Maintenance agent on one stored maintenance_input view')
    parser.add_argument('--view', required=True, help='a JSON file with a maintenance_input view')
    parser.add_argument('--db', default=':memory:',
                        help="the work-order database; ':memory:' starts empty every run, a file keeps the orders")
    args = parser.parse_args()
    with open(args.view) as file:
        view = json.load(file)

    print(f'>>>>>>>> Maintenance agent: machine {view["context"]["machine_id"]} '
          f'at {view["context"]["simulation_time"]} <<<<<<<<')
    proposal, log_dic = asyncio.run(run_case(view, args.db))
    if not log_dic['guard']:
        print(f'summary:\n{log_dic["summary"]}\n')
        print(f'tool calls: {[call["tool"] for call in log_dic["tool_calls"]]}')
        print(f'answer: {json.dumps(log_dic["answer"], indent=1)}')
        print(f'checked: {json.dumps(log_dic["checked"], indent=1)}')
    print(f'proposal: {json.dumps(proposal, indent=1)}')
    print(f'time: {log_dic["seconds"]} s, log: {log_dic["log_file"]}')
