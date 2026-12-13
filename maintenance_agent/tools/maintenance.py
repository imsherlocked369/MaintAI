"""Tools of the Maintenance agent: maintenance history, procedures, engineers and work orders.
The machine and the time come from the case, so the agent cannot look past as_of.
Self-check: python tools/maintenance.py
"""
import csv
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

################ Parameters ################

HORIZON_HOURS = 24  # the prediction looks one day ahead, so a job has to finish by as_of + 24 h
NEW_PART_DAYS = 30  # only 13 of 761 failures came within 30 days of a replacement
HIGH_RISK = 0.9  # shortcut: placeholder, to be set once the prediction model exists
TIME_FORMAT = '%Y-%m-%d %H:%M'
OPEN_STATUSES = ('draft', 'approved')  # these block the engineer's time and the part
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'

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
    db = sqlite3.connect(db_path)
    db.execute('''CREATE TABLE IF NOT EXISTS work_orders (
                      id INTEGER PRIMARY KEY, case_id INTEGER, machine_id INTEGER, parts TEXT,
                      action TEXT, engineer TEXT, start TEXT, end TEXT,
                      priority TEXT, status TEXT, reason TEXT)''')
    return db


def insert_work_order(db, order):
    """Saves one work order and returns its id. Also used for the bookings of the test cases."""
    cursor = db.execute('''INSERT INTO work_orders
                               (case_id, machine_id, parts, action, engineer, start, end, priority, status, reason)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                        (order['case_id'], order['machine_id'], ' '.join(order['parts']), order['action'],
                         order['engineer'], order['start'], order['end'], order.get('priority'),
                         order.get('status', 'draft'), order.get('reason', '')))
    db.commit()  # written at once, so a crash does not lose the draft
    return cursor.lastrowid

################ Priority ################

def get_priority(risk, action, on_call, part_is_new, errors_unclear):
    """High, medium or low, by the rule in the plan, so the same facts always give the same priority."""
    if risk >= HIGH_RISK or on_call:
        return 'high'
    if action == 'inspect' and (part_is_new or errors_unclear):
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
    """The six tools for one case. The machine and as_of come from the case, not from the agent."""

    def __init__(self, case, db, data_dir=DATA_DIR):
        self.case = case
        self.machine_id = case['machine_id']
        self.as_of = datetime.strptime(case['as_of'], TIME_FORMAT)
        self.deadline = self.as_of + timedelta(hours=HORIZON_HOURS)
        self.replacement_dic = load_maintenance(data_dir / 'raw' / 'PdM_maint.csv')
        self.engineer_dic = load_engineers(data_dir / 'engineers.csv')
        self.procedure_dic = load_procedures(data_dir / 'procedures.json')
        self.db = db
        self.call_list = []  # every tool call, for the audit log

    def record(self, tool_name, inputs, result):
        self.call_list.append({'tool': tool_name, 'input': inputs, 'result': result})
        return result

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

    def booked_hours(self, engineer):
        hour_set = set()
        for start, end in self.db.execute(
                f'SELECT start, end FROM work_orders WHERE engineer = ? AND status IN {OPEN_STATUSES}', (engineer,)):
            hour = datetime.strptime(start, TIME_FORMAT)
            while hour < datetime.strptime(end, TIME_FORMAT):
                hour_set.add(hour)
                hour += timedelta(hours=1)
        return hour_set

    def open_orders(self):
        rows = self.db.execute(f'''SELECT id, parts, action, engineer, start, end, status FROM work_orders
                                   WHERE machine_id = ? AND status IN {OPEN_STATUSES}''', (self.machine_id,))
        return [{'id': row[0], 'parts': row[1].split(), 'action': row[2], 'engineer': row[3],
                 'start': row[4], 'end': row[5], 'status': row[6]} for row in rows]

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

    ## The six tools the agent sees

    def get_maintenance_history(self) -> dict:
        """Shows how long ago each part of the machine was last replaced."""
        result = {part: f'replaced {days} days ago' if days is not None else 'no replacement on record'
                  for part, days in self.part_age_dic().items()}
        return self.record('get_maintenance_history', {}, result)

    def get_inspection_procedure(self, error_codes: list[str]) -> dict:
        """Finds the parts that the error codes point to, and the steps and hours to inspect or replace a part.

        Args:
            error_codes: the recent error codes of the machine, e.g. ['error2', 'error3'].
        """
        part_list, unknown_codes = self.likely_parts(error_codes)
        result = {'likely_parts': part_list, 'unknown_codes': unknown_codes,
                  'inspect': self.procedure_dic['actions']['inspect'],
                  'replace': self.procedure_dic['actions']['replace']}
        return self.record('get_inspection_procedure', {'error_codes': error_codes}, result)

    def get_available_engineers(self) -> dict:
        """Shows when each engineer is free between now and the deadline. A call-out of the on-call engineer is expensive."""
        hour_list = [self.as_of + timedelta(hours=i) for i in range(HORIZON_HOURS)]
        engineer_list = []
        for engineer, shift in self.engineer_dic.items():
            booked = self.booked_hours(engineer)
            free_list = [hour for hour in hour_list if self.on_shift(engineer, hour) and hour not in booked]
            engineer_list.append({'engineer': engineer, 'on_call': shift['on_call'], 'free': to_ranges(free_list)})
        result = {'now': f'{self.as_of:%Y-%m-%d %H:%M}', 'deadline': f'{self.deadline:%Y-%m-%d %H:%M}',
                  'engineers': engineer_list}
        return self.record('get_available_engineers', {}, result)

    def get_existing_work_orders(self) -> list:
        """Lists the open work orders of the machine, so the same job is not planned twice."""
        return self.record('get_existing_work_orders', {}, self.open_orders())

    def check_schedule(self, action: str, parts: list[str], engineer: str, start: str) -> dict:
        """Checks a plan without saving it. Problems block the plan; warnings do not, but need a reason.

        Args:
            action: 'inspect' or 'replace'.
            parts: the parts of the job, e.g. ['comp2'].
            engineer: the engineer, e.g. 'E1'.
            start: the start time on the hour, e.g. '2015-01-31 08:00'.
        """
        inputs = {'action': action, 'parts': parts, 'engineer': engineer, 'start': start}
        return self.record('check_schedule', inputs, self.check_plan(action, parts, engineer, start))

    def create_work_order_draft(self, action: str, parts: list[str], engineer: str, start: str, reason: str) -> dict:
        """Saves the plan as a draft work order for the human to approve. It is checked again first.

        Args:
            action: 'inspect' or 'replace'.
            parts: the parts of the job, e.g. ['comp2'].
            engineer: the engineer, e.g. 'E1'.
            start: the start time on the hour, e.g. '2015-01-31 08:00'.
            reason: why this plan, in one or two sentences, including the reason for any warning.
        """
        inputs = {'action': action, 'parts': parts, 'engineer': engineer, 'start': start, 'reason': reason}
        check = self.check_plan(action, parts, engineer, start)
        if not check['ok']:
            return self.record('create_work_order_draft', inputs, check)

        age_dic = self.part_age_dic()
        part_is_new = any(age_dic[part] is not None and age_dic[part] < NEW_PART_DAYS for part in parts)
        errors_unclear = not self.likely_parts([error['code'] for error in self.case['errors']])[0]
        priority = get_priority(self.case['risk'], action, self.engineer_dic[engineer]['on_call'],
                                part_is_new, errors_unclear)
        draft_id = insert_work_order(self.db, {'case_id': self.case['case_id'], 'machine_id': self.machine_id,
                                               'parts': parts, 'action': action, 'engineer': engineer,
                                               'start': start, 'end': check['end'], 'priority': priority,
                                               'reason': reason})
        result = {'ok': True, 'draft_id': draft_id, 'priority': priority, 'end': check['end'],
                  'warnings': check['warnings']}
        return self.record('create_work_order_draft', inputs, result)

################ Self-check ################

if __name__ == '__main__':
    print('>>>>>>>> Self-check of the Maintenance tools <<<<<<<<')
    db = open_db(':memory:')  # a fresh table that disappears afterwards

    ## Case 1: machine 41, error1 at 06:00, comp1 failed on 2015-02-01 06:00
    case = {'case_id': 1, 'machine_id': 41, 'as_of': '2015-01-31 07:00', 'risk': 0.82,
            'errors': [{'time': '2015-01-31 06:00', 'code': 'error1'}]}
    tools = MaintenanceTools(case, db)

    history_dic = tools.get_maintenance_history()
    print(f'history: {history_dic}')
    assert tools.part_age_dic()['comp1'] >= NEW_PART_DAYS

    # at the moment of the failure the replacement is in the file, but must not be counted yet
    failure_tools = MaintenanceTools(dict(case, as_of='2015-02-01 06:00'), db)
    assert failure_tools.part_age_dic()['comp1'] > 0

    procedure_dic = tools.get_inspection_procedure(['error2', 'error3'])
    assert procedure_dic['likely_parts'] == ['comp2'] and procedure_dic['unknown_codes'] == []
    assert tools.get_inspection_procedure(['error9'])['unknown_codes'] == ['error9']

    engineer_dic = {e['engineer']: e for e in tools.get_available_engineers()['engineers']}
    print(f'E1 free: {engineer_dic["E1"]["free"]}')
    assert engineer_dic['E1']['free'][0] == '2015-01-31 07:00 to 2015-01-31 14:00'
    assert engineer_dic['E4']['on_call']

    ## A good plan, then the plans that must be refused
    assert tools.check_schedule('replace', ['comp1'], 'E1', '2015-01-31 08:00')['ok']
    draft = tools.create_work_order_draft('replace', ['comp1'], 'E1', '2015-01-31 08:00', 'error1 points to comp1')
    print(f'draft: {draft}')
    assert draft['ok'] and draft['priority'] == 'medium'

    refused_dic = {
        'duplicate': tools.check_schedule('inspect', ['comp1'], 'E1', '2015-01-31 11:00'),
        'overlap': tools.check_schedule('inspect', ['comp2'], 'E1', '2015-01-31 09:00'),
        'past deadline': tools.check_schedule('replace', ['comp2'], 'E3', '2015-02-01 06:00'),
        'outside shift': tools.check_schedule('inspect', ['comp2'], 'E1', '2015-01-31 15:00'),
        'not on the hour': tools.check_schedule('inspect', ['comp2'], 'E1', '2015-01-31 12:30'),
        'unknown engineer': tools.check_schedule('inspect', ['comp2'], 'E9', '2015-01-31 12:00'),
    }
    for name, check in refused_dic.items():
        print(f'{name}: {check["problems"]}')
        assert not check['ok']

    on_call = tools.check_schedule('inspect', ['comp2'], 'E4', '2015-01-31 20:00')
    assert on_call['ok'] and 'on call' in on_call['warnings'][0]

    ## Case 2: machine 39, comp3 replaced on 2015-01-31, so 12 days old
    new_part_tools = MaintenanceTools({'case_id': 2, 'machine_id': 39, 'as_of': '2015-02-12 07:00', 'risk': 0.8,
                                       'errors': [{'time': '2015-02-12 06:00', 'code': 'error4'}]}, db)
    assert new_part_tools.part_age_dic()['comp3'] == 12
    assert 'replaced only 12 days' in new_part_tools.check_schedule('replace', ['comp3'], 'E1', '2015-02-12 08:00')['warnings'][0]
    low = new_part_tools.create_work_order_draft('inspect', ['comp3'], 'E1', '2015-02-12 08:00', 'new part, check first')
    assert low['priority'] == 'low'

    ## The priority rule on its own
    assert get_priority(0.95, 'replace', False, False, False) == 'high'
    assert get_priority(0.5, 'replace', True, False, False) == 'high'
    assert get_priority(0.5, 'inspect', False, False, True) == 'low'
    assert get_priority(0.5, 'replace', False, True, False) == 'medium'

    print(f'tool calls recorded: {len(tools.call_list)}')
    print('self-check passed')
