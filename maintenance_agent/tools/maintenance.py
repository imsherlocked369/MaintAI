"""Tools of the Maintenance agent: maintenance history, procedures, engineers and work orders.
The machine and the time come from the case, so the agent cannot look past as_of.
Self-check: python tools/maintenance.py
"""
import csv
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

################ Parameters ################

HORIZON_HOURS = 24  # the prediction looks one day ahead, so a job has to finish by as_of + 24 h
NEW_PART_DAYS = 30  # only 13 of 761 failures came within 30 days of a replacement
MAX_TOOL_CALLS = 12  # from the MaintAI plan; a normal run needs about 7, so a few refused plans still fit
TIME_FORMAT = '%Y-%m-%d %H:%M'
OPEN_STATUSES = ('draft', 'approved')  # these block the engineer's time and the part
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
LIMIT_RESULT = {'ok': False, 'problems': [f'the limit of {MAX_TOOL_CALLS} tool calls is reached, call submit_answer now']}

## Argument types of the tools, with the descriptions the model sees
Action = Annotated[Literal['inspect', 'replace'], Field(description="'inspect' or 'replace'")]
Parts = Annotated[list[str], Field(description="the parts of the job, e.g. ['comp3']")]
Engineer = Annotated[str, Field(description="the engineer, e.g. 'E2'")]
Start = Annotated[str, Field(description="the start time on the hour, e.g. '2015-12-15 15:00'")]

################ Loading the data ################

def load_maintenance(path):
    """Replacement times per (machine, part), oldest first."""
    replacement_dic = {}
    with open(path, newline='') as file:
        for row in csv.DictReader(file):
            key = (int(row['machineID']), row['comp'])
            replacement_dic.setdefault(key, []).append(datetime.strptime(row['datetime'], '%Y-%m-%d %H:%M:%S'))
    for time_list in replacement_dic.values():
        time_list.sort()
    return replacement_dic


def load_engineers(path):
    with open(path, newline='') as file:
        return {row['engineer']: {'start': int(row['start'][:2]), 'end': int(row['end'][:2]),
                                  'on_call': row['on_call'] == 'yes'}
                for row in csv.DictReader(file)}


def load_procedures(path):
    with open(path) as file:
        return json.load(file)

################ Work-order table ################

def open_db(db_path):
    """Opens the work-order database and creates the table on first use."""
    # the framework runs tools in a worker thread; safe, since the agent runs one tool call at a time
    db = sqlite3.connect(db_path, check_same_thread=False)
    db.execute('''CREATE TABLE IF NOT EXISTS work_orders (
                      id INTEGER PRIMARY KEY, case_id TEXT, machine_id INTEGER, parts TEXT,
                      action TEXT, engineer TEXT, start TEXT, end TEXT,
                      priority TEXT, status TEXT, reason TEXT)''')
    return db


def insert_work_order(db, order):
    """Saves one work order and returns its id. Also used for the bookings of the test cases."""
    cursor = db.execute('''INSERT INTO work_orders
                               (case_id, machine_id, parts, action, engineer, start, end, priority, status, reason)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                        (str(order['case_id']), order['machine_id'], ' '.join(order['parts']), order['action'],
                         order['engineer'], order['start'], order['end'], order.get('priority'),
                         order.get('status', 'draft'), order.get('reason', '')))
    db.commit()  # written at once, so a crash does not lose the draft
    return cursor.lastrowid


def update_work_orders(db, work_order_ids, approved):
    """After the human decision: approved drafts stay booked, rejected ones are cancelled. Returns the number changed."""
    if type(approved) is not bool or not all(type(i) is int for i in work_order_ids):
        raise ValueError('work_order_ids must be integers and approved True or False')
    # only drafts change, so a decision cannot reopen a cancelled or replaced order
    status = 'approved' if approved else 'cancelled'
    changed = 0
    for work_order_id in work_order_ids:
        changed += db.execute("UPDATE work_orders SET status = ? WHERE id = ? AND status = 'draft'",
                              (status, work_order_id)).rowcount
    db.commit()
    return changed

################ Priority ################

def get_priority(action, on_call, part_is_new, errors_mismatch):
    """High, medium or low, by the rule in the plan, so the same facts always give the same priority."""
    # no risk score here, since the model's scores are not calibrated and each part has its own threshold
    if on_call:
        return 'high'
    if action == 'inspect' and (part_is_new or errors_mismatch):
        return 'low'
    return 'medium'

################ The tools ################

def to_ranges(hour_list):
    """Joins whole hours that follow each other into 'from to until' text."""
    range_list = []
    for hour in hour_list:
        if range_list and range_list[-1][1] == hour:
            range_list[-1][1] = hour + timedelta(hours=1)
        else:
            range_list.append([hour, hour + timedelta(hours=1)])
    return [f'{start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}' for start, end in range_list]


class MaintenanceTools:
    """The seven tools for one case. The machine and as_of come from the case, not from the agent."""

    def __init__(self, case, db, data_dir=DATA_DIR):
        self.case = case
        self.case_id = str(case['case_id'])
        self.machine_id = case['machine_id']
        self.as_of = datetime.strptime(case['as_of'], TIME_FORMAT)
        self.deadline = self.as_of + timedelta(hours=HORIZON_HOURS)
        self.replacement_dic = load_maintenance(data_dir / 'raw' / 'PdM_maint.csv')
        self.engineer_dic = load_engineers(data_dir / 'engineers.csv')
        self.procedure_dic = load_procedures(data_dir / 'procedures.json')
        self.db = db
        self.call_list = []  # every tool call, for the audit log
        self.answer = None  # filled by submit_answer

    def record(self, tool_name, inputs, result):
        self.call_list.append({'tool': tool_name, 'input': inputs, 'result': result})
        return result

    def limit_reached(self):
        return len(self.call_list) >= MAX_TOOL_CALLS

    def tool_list(self):
        """The seven tools, in the order the prompt names them."""
        return [self.get_inspection_procedure, self.get_maintenance_history, self.get_existing_work_orders,
                self.get_available_engineers, self.check_schedule, self.create_work_order_draft, self.submit_answer]

    ## Helpers that the tools share

    def part_age_dic(self):
        """Days since each part was last replaced, counting only replacements before as_of."""
        age_dic = {}
        for part in self.procedure_dic['parts']:
            # strictly before as_of, since a failure is recorded together with its replacement
            earlier_list = [t for t in self.replacement_dic.get((self.machine_id, part), []) if t < self.as_of]
            age_dic[part] = (self.as_of - earlier_list[-1]).days if earlier_list else None
        return age_dic

    def likely_parts(self, error_codes):
        part_list = [part for part, info in self.procedure_dic['parts'].items()
                     if set(info['errors']) & set(error_codes)]
        known_codes = {code for info in self.procedure_dic['parts'].values() for code in info['errors']}
        return part_list, sorted(set(error_codes) - known_codes)

    def on_shift(self, engineer, hour):
        shift = self.engineer_dic[engineer]
        if shift['start'] < shift['end']:
            return shift['start'] <= hour.hour < shift['end']
        return hour.hour >= shift['start'] or hour.hour < shift['end']  # a night shift such as 22-06

    # work orders of this case are left out of the next two, since an alternative replaces the case's own draft
    def booked_hours(self, engineer):
        hour_set = set()
        for start, end in self.db.execute(f'''SELECT start, end FROM work_orders
                                               WHERE engineer = ? AND case_id != ? AND status IN {OPEN_STATUSES}''',
                                          (engineer, self.case_id)):
            hour = datetime.strptime(start, TIME_FORMAT)
            while hour < datetime.strptime(end, TIME_FORMAT):
                hour_set.add(hour)
                hour += timedelta(hours=1)
        return hour_set

    def open_orders(self):
        # only orders that end after as_of, since a job whose slot has passed is done or expired
        rows = self.db.execute(f'''SELECT id, parts, action, engineer, start, end, status FROM work_orders
                                   WHERE machine_id = ? AND case_id != ? AND status IN {OPEN_STATUSES}
                                   AND end > ?''',
                               (self.machine_id, self.case_id, f'{self.as_of:%Y-%m-%d %H:%M}'))
        return [{'id': row[0], 'parts': row[1].split(), 'action': row[2], 'engineer': row[3],
                 'start': row[4], 'end': row[5], 'status': row[6]} for row in rows]

    def priority_for(self, action, parts, engineer):
        age_dic = self.part_age_dic()
        part_is_new = any(age_dic[part] is not None and age_dic[part] < NEW_PART_DAYS for part in parts)
        # a mismatch when none of the recent error codes points to a part of this job
        errors_mismatch = not set(self.likely_parts(list(self.case['error_counts']))[0]) & set(parts)
        return get_priority(action, self.engineer_dic[engineer]['on_call'], part_is_new, errors_mismatch)

    def check_plan(self, action, parts, engineer, start):
        """The checks behind check_schedule and create_work_order_draft, without recording a call."""
        problem_list, warning_list = [], []
        if action not in self.procedure_dic['actions']:
            problem_list.append(f'unknown action {action}, use inspect or replace')
        if not parts or any(part not in self.procedure_dic['parts'] for part in parts):
            problem_list.append(f'unknown parts {parts}, use comp1 to comp4')
        if engineer not in self.engineer_dic:
            problem_list.append(f'unknown engineer {engineer}')
        try:
            start_time = datetime.strptime(start, TIME_FORMAT)
        except ValueError:
            problem_list.append(f'start must look like {self.as_of:%Y-%m-%d %H:%M}')
        if problem_list:
            return {'ok': False, 'problems': problem_list, 'warnings': []}

        # shortcut: whole hours only, like the dataset; needs minutes if a job ever lasts e.g. 1.5 hours
        if start_time.minute:
            problem_list.append('start must be on the hour')
        hours = self.procedure_dic['actions'][action]['hours'] * len(parts)  # two parts take twice as long
        end_time = start_time + timedelta(hours=hours)
        if start_time < self.as_of:
            problem_list.append(f'start is before the current time {self.as_of:%Y-%m-%d %H:%M}')
        if end_time > self.deadline:
            problem_list.append(f'the job ends after the deadline {self.deadline:%Y-%m-%d %H:%M}')

        job_hours = [start_time + timedelta(hours=i) for i in range(hours)]
        if not all(self.on_shift(engineer, hour) for hour in job_hours):
            problem_list.append(f'the job is outside the shift of {engineer}')
        busy_hours = sorted(set(job_hours) & self.booked_hours(engineer))
        if busy_hours:
            problem_list.append(f'{engineer} is already booked at ' + ', '.join(to_ranges(busy_hours)))
        for order in self.open_orders():
            if set(order['parts']) & set(parts):
                problem_list.append(f'work order {order["id"]} is already open for {" ".join(order["parts"])}')

        age_dic = self.part_age_dic()
        if action == 'replace':
            for part in parts:
                if age_dic[part] is not None and age_dic[part] < NEW_PART_DAYS:
                    warning_list.append(f'{part} was replaced only {age_dic[part]} days ago, consider inspecting first')
        if self.engineer_dic[engineer]['on_call']:
            warning_list.append(f'{engineer} is on call, so this is an expensive call-out')
        return {'ok': not problem_list, 'end': f'{end_time:%Y-%m-%d %H:%M}',
                'problems': problem_list, 'warnings': warning_list}

    ## The seven tools the agent sees

    def get_maintenance_history(self) -> dict:
        """Shows how long ago each part of the machine was last replaced."""
        if self.limit_reached():
            return self.record('get_maintenance_history', {}, LIMIT_RESULT)
        result = {part: f'replaced {days} days ago' if days is not None else 'no replacement on record'
                  for part, days in self.part_age_dic().items()}
        return self.record('get_maintenance_history', {}, result)

    def get_inspection_procedure(
            self,
            error_codes: Annotated[list[str], Field(description="the recent error codes, e.g. ['error4']")]) -> dict:
        """Finds the parts that the error codes point to, and the steps and hours to inspect or replace a part."""
        inputs = {'error_codes': error_codes}
        if self.limit_reached():
            return self.record('get_inspection_procedure', inputs, LIMIT_RESULT)
        part_list, unknown_codes = self.likely_parts(error_codes)
        result = {'likely_parts': part_list, 'unknown_codes': unknown_codes,
                  'inspect': self.procedure_dic['actions']['inspect'],
                  'replace': self.procedure_dic['actions']['replace']}
        return self.record('get_inspection_procedure', inputs, result)

    def get_available_engineers(self) -> dict:
        """Shows when each engineer is free between now and the deadline. A call-out of the on-call engineer is expensive."""
        if self.limit_reached():
            return self.record('get_available_engineers', {}, LIMIT_RESULT)
        hour_list = [self.as_of + timedelta(hours=i) for i in range(HORIZON_HOURS)]
        engineer_list = []
        for engineer, shift in self.engineer_dic.items():
            booked = self.booked_hours(engineer)
            free_list = [hour for hour in hour_list if self.on_shift(engineer, hour) and hour not in booked]
            engineer_list.append({'engineer': engineer, 'on_call': shift['on_call'], 'free': to_ranges(free_list)})
        result = {'now': f'{self.as_of:%Y-%m-%d %H:%M}', 'deadline': f'{self.deadline:%Y-%m-%d %H:%M}',
                  'engineers': engineer_list}
        return self.record('get_available_engineers', {}, result)

    def get_existing_work_orders(self) -> list | dict:
        """Lists the open work orders of the machine, so the same job is not planned twice."""
        if self.limit_reached():
            return self.record('get_existing_work_orders', {}, LIMIT_RESULT)
        return self.record('get_existing_work_orders', {}, self.open_orders())

    def check_schedule(self, action: Action, parts: Parts, engineer: Engineer, start: Start) -> dict:
        """Checks a plan without saving it. Problems block the plan; warnings do not, but need a reason."""
        inputs = {'action': action, 'parts': parts, 'engineer': engineer, 'start': start}
        if self.limit_reached():
            return self.record('check_schedule', inputs, LIMIT_RESULT)
        return self.record('check_schedule', inputs, self.check_plan(action, parts, engineer, start))

    def create_work_order_draft(
            self, action: Action, parts: Parts, engineer: Engineer, start: Start,
            reason: Annotated[str, Field(description='why this plan, in one or two sentences')]) -> dict:
        """Saves the recommended plan as a draft work order for the human to approve. It is checked again first."""
        inputs = {'action': action, 'parts': parts, 'engineer': engineer, 'start': start, 'reason': reason}
        if self.limit_reached():
            return self.record('create_work_order_draft', inputs, LIMIT_RESULT)
        check = self.check_plan(action, parts, engineer, start)
        if not check['ok']:
            return self.record('create_work_order_draft', inputs, check)

        priority = self.priority_for(action, parts, engineer)
        draft_id = insert_work_order(self.db, {'case_id': self.case_id, 'machine_id': self.machine_id,
                                               'parts': parts, 'action': action, 'engineer': engineer,
                                               'start': start, 'end': check['end'], 'priority': priority,
                                               'reason': reason})
        result = {'ok': True, 'draft_id': draft_id, 'priority': priority, 'end': check['end'],
                  'warnings': check['warnings']}
        return self.record('create_work_order_draft', inputs, result)

    # always allowed, also past the tool-call limit, so the agent can still finish
    def submit_answer(
            self,
            status: Annotated[Literal['plan', 'already_open', 'escalate'],
                              Field(description='plan when the recommended plan was saved as a work order')],
            reason: Annotated[str, Field(description='why this answer, in one or two sentences, '
                                                     'including why any warning is acceptable')],
            draft_id: Annotated[int | None, Field(description='the id from create_work_order_draft, for status plan')] = None,
            alt_action: Annotated[Literal['inspect', 'replace'] | None,
                                  Field(description='the alternative plan, checked but not saved')] = None,
            alt_parts: Annotated[list[str] | None, Field(description='the parts of the alternative')] = None,
            alt_engineer: Annotated[str | None, Field(description='the engineer of the alternative')] = None,
            alt_start: Annotated[str | None, Field(description='the start of the alternative, on the hour')] = None,
            alt_reason: Annotated[str | None, Field(description='why the alternative, in one sentence')] = None,
            message: Annotated[str, Field(description='the work order id for already_open, '
                                                      'or the reason for escalate')] = '') -> str:
        """Submits your final answer. Call it once, at the end."""
        self.answer = {'status': status, 'reason': reason, 'draft_id': draft_id, 'alt_action': alt_action,
                       'alt_parts': alt_parts, 'alt_engineer': alt_engineer, 'alt_start': alt_start,
                       'alt_reason': alt_reason, 'message': message}
        return self.record('submit_answer', self.answer, 'answer received')

################ Self-check ################

if __name__ == '__main__':
    print('>>>>>>>> Self-check of the Maintenance tools <<<<<<<<')
    db = open_db(':memory:')  # a fresh table that disappears afterwards

    ## Case 1: the Diagnostic agent's run DEV02, machine 11 with comp3 flagged and error4 once
    case = {'case_id': 1, 'machine_id': 11, 'as_of': '2015-12-15 14:00',
            'flagged_parts': ['comp3'], 'error_counts': {'error4': 1}}
    tools = MaintenanceTools(case, db)

    history_dic = tools.get_maintenance_history()
    print(f'history: {history_dic}')
    assert tools.part_age_dic()['comp3'] == 74  # the handoff says 74.33 days

    # machine 41: at the moment of a failure the replacement is in the file, but must not be counted yet
    failure_tools = MaintenanceTools({'case_id': 0, 'machine_id': 41, 'as_of': '2015-02-01 06:00',
                                      'flagged_parts': ['comp1'], 'error_counts': {'error1': 1}}, db)
    assert failure_tools.part_age_dic()['comp1'] > 0

    procedure_dic = tools.get_inspection_procedure(['error4'])
    assert procedure_dic['likely_parts'] == ['comp3'] and procedure_dic['unknown_codes'] == []
    assert tools.get_inspection_procedure(['error2', 'error3'])['likely_parts'] == ['comp2']
    assert tools.get_inspection_procedure(['error9'])['unknown_codes'] == ['error9']

    engineer_dic = {e['engineer']: e for e in tools.get_available_engineers()['engineers']}
    print(f'E2 free: {engineer_dic["E2"]["free"]}')
    assert engineer_dic['E2']['free'] == ['2015-12-15 14:00 to 2015-12-15 22:00']
    assert engineer_dic['E1']['free'] == ['2015-12-16 06:00 to 2015-12-16 14:00']  # E1 is off until the next morning
    assert engineer_dic['E4']['on_call']

    ## A good plan, and an alternative that must not clash with the case's own draft
    assert tools.check_schedule('replace', ['comp3'], 'E2', '2015-12-15 15:00')['ok']
    draft = tools.create_work_order_draft('replace', ['comp3'], 'E2', '2015-12-15 15:00', 'comp3 flagged, error4 agrees')
    print(f'draft: {draft}')
    assert draft['ok'] and draft['priority'] == 'medium'
    assert tools.check_schedule('inspect', ['comp3'], 'E2', '2015-12-15 15:00')['ok']

    ## Another case on the same machine: the draft of case 1 now blocks the part and E2's time
    other_tools = MaintenanceTools(dict(case, case_id=2), db)
    refused_dic = {
        'duplicate': other_tools.check_schedule('inspect', ['comp3'], 'E2', '2015-12-15 18:00'),
        'overlap': other_tools.check_schedule('inspect', ['comp2'], 'E2', '2015-12-15 16:00'),
        'past deadline': other_tools.check_schedule('replace', ['comp2'], 'E1', '2015-12-16 13:00'),
        'outside shift': other_tools.check_schedule('inspect', ['comp2'], 'E1', '2015-12-15 15:00'),
        'not on the hour': other_tools.check_schedule('inspect', ['comp2'], 'E2', '2015-12-15 18:30'),
        'unknown engineer': other_tools.check_schedule('inspect', ['comp2'], 'E9', '2015-12-15 18:00'),
    }
    for name, check in refused_dic.items():
        print(f'{name}: {check["problems"]}')
        assert not check['ok']

    ## A case two days later: the draft of case 1 ended on 15 Dec, so it no longer blocks comp3
    later_tools = MaintenanceTools(dict(case, case_id=3, as_of='2015-12-17 14:00'), db)
    assert later_tools.get_existing_work_orders() == []
    assert later_tools.check_schedule('inspect', ['comp3'], 'E2', '2015-12-17 14:00')['ok']

    ## Warnings and priorities, in a fresh toolbox of case 1 so the tool-call limit is not reached
    more_tools = MaintenanceTools(case, db)
    on_call = more_tools.check_schedule('inspect', ['comp2'], 'E4', '2015-12-15 23:00')
    assert on_call['ok'] and 'on call' in on_call['warnings'][0]
    new_part = more_tools.check_schedule('replace', ['comp1'], 'E2', '2015-12-15 18:00')
    assert 'replaced only 14 days' in new_part['warnings'][0]  # comp1 of machine 11 is 14 days old
    call_out = more_tools.create_work_order_draft('inspect', ['comp2'], 'E4', '2015-12-15 23:00', 'E2 is booked')
    mismatch = more_tools.create_work_order_draft('inspect', ['comp4'], 'E3', '2015-12-16 01:00', 'no error points to comp4')
    print(f'call-out: {call_out["priority"]}, mismatch: {mismatch["priority"]}')
    assert call_out['priority'] == 'high' and mismatch['priority'] == 'low'

    assert get_priority('replace', True, False, False) == 'high'
    assert get_priority('inspect', False, True, False) == 'low'
    assert get_priority('inspect', False, False, True) == 'low'
    assert get_priority('replace', False, True, False) == 'medium'

    ## The human decision: an approved draft keeps blocking, a rejected one releases the engineer and the part
    assert update_work_orders(db, [draft['draft_id']], True) == 1
    assert update_work_orders(db, [call_out['draft_id']], False) == 1
    assert update_work_orders(db, [call_out['draft_id']], True) == 0  # a cancelled order is not reopened
    status_dic = dict(db.execute('SELECT id, status FROM work_orders').fetchall())
    print(f'after the decisions: {status_dic}')
    assert status_dic[draft['draft_id']] == 'approved' and status_dic[call_out['draft_id']] == 'cancelled'
    decided_tools = MaintenanceTools(dict(case, case_id=4), db)
    assert not decided_tools.check_schedule('inspect', ['comp3'], 'E2', '2015-12-15 18:00')['ok']  # approved
    assert decided_tools.check_schedule('inspect', ['comp2'], 'E4', '2015-12-15 23:00')['ok']  # cancelled

    ## The tool-call limit: tools refuse after MAX_TOOL_CALLS calls, but submit_answer still works
    limit_tools = MaintenanceTools(case, db)
    for _ in range(MAX_TOOL_CALLS):
        limit_tools.get_maintenance_history()
    assert limit_tools.get_available_engineers() == LIMIT_RESULT
    assert limit_tools.submit_answer('escalate', 'test of the limit') == 'answer received'
    assert limit_tools.answer['status'] == 'escalate'

    print(f'tool calls recorded: {len(tools.call_list)}')
    print('self-check passed')
