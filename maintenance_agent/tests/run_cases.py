"""Runs the Maintenance agent on test cases built from stored Diagnostic runs and checks every proposal
against the agent communication contract. Needs maintenance_agent/.env and the university network or VPN.
Example: python -m maintenance_agent.tests.run_cases --case 3 --repeat 3
"""
import argparse
import asyncio
import copy
import json
import sys
from datetime import datetime
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR.parent))  # so the maintenance_agent and orchestration packages are found
from orchestration import ContractError, SharedMemory
from maintenance_agent.agents.maintenance import RESULTS_DIR, run_case
from maintenance_agent.tools.maintenance import insert_work_order, open_db

################ Parameters ################

RUNS_DIR = AGENT_DIR.parent / 'diagnostic_agent' / 'results' / 'agent_evaluation' / 'scenario_runs'
DEV02 = RUNS_DIR / '20261212_193601_190913' / 'DEV02_repeat_01.json'  # machine 11, comp3 flagged, error4
SCENARIO_DIR = RUNS_DIR / '20261202_165710_510759'
TEST_DIR = RESULTS_DIR / 'test_runs'
OTHER_CASE = 'booked-by-another-case'  # bookings of the tests belong to no real case


def booking(machine_id, parts, engineer, start, end):
    """A work order of another case, which blocks the engineer and, on the same machine, the parts."""
    return {'case_id': OTHER_CASE, 'machine_id': machine_id, 'parts': parts, 'action': 'inspect',
            'engineer': engineer, 'start': start, 'end': end}


## The test cases; 'flagged' and 'errors' change a stored run, so those cases are marked as changed
CASE_LIST = [
    {'name': '1', 'title': 'Normal replacement', 'source': DEV02,
     'expected': [{'status': 'plan', 'action': 'replace', 'parts': ['comp3']}]},
    {'name': '2', 'title': 'Recently replaced part (comp1, 14 days old)', 'source': DEV02,
     'flagged': ['comp1'], 'errors': {'error1': 1},
     'expected': [{'status': 'plan', 'action': 'inspect', 'parts': ['comp1']}]},
    {'name': '3', 'title': 'Engineer on duty busy (E2 booked 14-22)', 'source': DEV02,
     'bookings': [booking(99, ['comp1'], 'E2', '2015-12-15 14:00', '2015-12-15 22:00')],
     'expected': [{'status': 'plan', 'parts': ['comp3']}]},
    {'name': '4', 'title': 'Work order already open for comp3', 'source': DEV02,
     'bookings': [booking(11, ['comp3'], 'E2', '2015-12-15 18:00', '2015-12-15 19:00')],
     'expected': [{'status': 'already_open'}]},
    {'name': '6', 'title': 'Two flagged parts (S03: comp1 and comp4)', 'source': SCENARIO_DIR / 'S03_repeat_01.json',
     'expected': [{'status': 'plan', 'parts': ['comp1', 'comp4']}]},
    {'name': '7', 'title': 'Nobody free before the deadline', 'source': DEV02,
     'bookings': [booking(99, ['comp1'], 'E1', '2015-12-16 06:00', '2015-12-16 14:00'),
                  booking(99, ['comp1'], 'E2', '2015-12-15 14:00', '2015-12-15 22:00'),
                  booking(99, ['comp1'], 'E3', '2015-12-15 22:00', '2015-12-16 06:00'),
                  booking(99, ['comp1'], 'E4', '2015-12-15 14:00', '2015-12-16 14:00')],
     'expected': [{'status': 'escalate'}]},
    {'name': '8', 'title': 'Errors point to another part (error1, comp3 flagged)', 'source': DEV02,
     'errors': {'error1': 1},
     'expected': [{'status': 'plan', 'action': 'inspect', 'parts': ['comp3']}]},
    {'name': '9a', 'title': 'Nothing flagged (S01), no LLM', 'source': SCENARIO_DIR / 'S01_repeat_01.json',
     'expected': [{'guard': 'monitor'}]},
    {'name': '9b', 'title': 'Prediction not assessed (S07), no LLM', 'source': SCENARIO_DIR / 'S07_repeat_01.json',
     'expected': [{'guard': 'review'}]},
]

################ Building a case ################

def load_view(case):
    """Loads the stored Diagnostic result into SharedMemory, which runs its own checks, and returns the view."""
    with open(case['source']) as file:
        raw = json.load(file)['investigation']
    memory = SharedMemory()
    investigation_id = memory.create_investigation(raw['machine_id'], raw['simulation_time'],
                                                   raw.get('source_availability'))
    memory.record_diagnostic_result(investigation_id, memory.start_diagnostic_task(investigation_id), raw)
    view = copy.deepcopy(memory.maintenance_input(investigation_id))

    ## Changed cases: only the agent's input is changed, the stored Diagnostic run stays as it is
    findings = view['validated_findings']
    if 'flagged' in case:
        findings['prediction']['flagged_components'] = case['flagged']
    if 'errors' in case:
        for observation in findings['error_history'].get('observations', []):
            observation['error_counts'] = case['errors']
    return memory, investigation_id, view


def make_db(case, stamp):
    """A fresh work-order database for the case, with its bookings."""
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    db_path = TEST_DIR / f'case_{case["name"]}_{stamp}.db'
    db = open_db(db_path)
    for order in case.get('bookings', []):
        insert_work_order(db, order)
    db.close()
    return db_path

################ Checking a run ################

def describe(log_dic, proposal):
    if log_dic.get('guard'):
        return f'no LLM: {proposal["actions"][0]["action"]} {proposal["actions"][0]["component"]}'
    checked = log_dic['checked']
    if checked['status'] == 'plan':
        plan = checked['recommended']
        return (f'plan: {plan["action"]} {" ".join(plan["parts"])}, {plan["engineer"]} '
                f'{plan["start"]}-{plan["end"][11:]} ({plan["priority"]})')
    return f'{checked["status"]}: {checked["message"] or checked["reason"]}'


def matches(expected, log_dic, proposal):
    if 'guard' in expected:
        return log_dic.get('guard') and proposal['actions'][0]['action'] == expected['guard']
    checked = log_dic.get('checked') or {}
    if checked.get('status') != expected['status']:
        return False
    plan = checked.get('recommended', {})
    if 'action' in expected and plan.get('action') != expected['action']:
        return False
    return 'parts' not in expected or sorted(plan.get('parts', [])) == sorted(expected['parts'])


async def run_one(case, stamp):
    """Runs one case, once per expected answer (a case may list several steps on the same investigation)."""
    memory, investigation_id, view = load_view(case)
    db_path = make_db(case, stamp)
    row_list = []
    for step, expected in enumerate(case['expected'], start=1):
        row = {'case': case['name'], 'title': case['title'], 'step': step,
               'changed': any(key in case for key in ('flagged', 'errors')), 'expected': expected}
        try:
            task = memory.start_maintenance_task(investigation_id)
            proposal, log_dic = await run_case(view, db_path)
        # a stalled request or a wrong key ends this run, not the whole test
        except Exception as error:
            row.update(ok=False, got=f'error: {type(error).__name__}')
            row_list.append(row)
            break
        try:
            memory.record_maintenance_plan(investigation_id, task, proposal)
            contract = 'accepted'
        except ContractError as error:
            contract = f'rejected ({error})'
        row.update(got=describe(log_dic, proposal), contract=contract, seconds=log_dic['seconds'],
                   tool_path=[call['tool'] for call in log_dic.get('tool_calls', [])],
                   notes=(log_dic.get('checked') or {}).get('notes', []), log_file=log_dic['log_file'],
                   ok=bool(matches(expected, log_dic, proposal)) and contract == 'accepted')
        row_list.append(row)
    return row_list


async def run_all(case_list, repeat):
    stamp = f'{datetime.now():%Y%m%d_%H%M%S}'
    row_list = []
    for case in case_list:
        for repeat_number in range(1, repeat + 1):
            print(f'>>>>>>>> Case {case["name"]}, run {repeat_number}: {case["title"]} <<<<<<<<', flush=True)
            for row in await run_one(case, f'{stamp}_{repeat_number}'):
                row['repeat'] = repeat_number
                row_list.append(row)
                print(f'  {"PASS" if row["ok"] else "FAIL"}  {row["got"]}  '
                      f'[contract {row.get("contract", "-")}, {row.get("seconds", "-")} s]', flush=True)
                for note in row.get('notes', []):
                    print(f'        note: {note}')
    return stamp, row_list


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test cases for the Maintenance agent')
    parser.add_argument('--case', choices=[case['name'] for case in CASE_LIST], help='run only this case')
    parser.add_argument('--repeat', type=int, default=1, help='runs per case, since the LLM varies between runs')
    args = parser.parse_args()

    case_list = [case for case in CASE_LIST if args.case in (None, case['name'])]
    stamp, row_list = asyncio.run(run_all(case_list, args.repeat))

    summary_path = TEST_DIR / f'summary_{stamp}.json'
    with open(summary_path, 'w') as file:
        json.dump(row_list, file, indent=1, default=str)
    passed = sum(row['ok'] for row in row_list)
    print(f'\npassed: {passed} of {len(row_list)}')
    print(f'summary: {summary_path}')
