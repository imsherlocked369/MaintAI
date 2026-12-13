"""Checks that a Microsoft Agent Framework agent can reach a Lehmus model and call a Maintenance tool.
Needs maintenance_agent/.env (see .env.example) and the university network or VPN.
Example: python tests/check_lehmus.py --api responses
"""
import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

from agent_framework import Agent
from agent_framework.openai import OpenAIChatClient, OpenAIChatCompletionClient
from dotenv import load_dotenv

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR.parent))  # so the maintenance_agent package is found from any folder
from maintenance_agent.tools.maintenance import MaintenanceTools, open_db

################ Parameters ################

# case 1 of the plan: machine 41, error1 at 06:00, comp1 last replaced 124 days before as_of
CASE = {'case_id': 1, 'machine_id': 41, 'as_of': '2015-01-31 07:00', 'risk': 0.82,
        'errors': [{'time': '2015-01-31 06:00', 'code': 'error1'}]}
EXPECTED_DAYS = '124'
INSTRUCTION = 'You help to plan machine maintenance. Answer only from your tool results and do not guess.'
QUESTION = 'How long ago was each part of the machine replaced? Use your tool and give one line per part.'

################ Running the check ################

def make_client(api, model):
    settings = {'model': model, 'api_key': os.environ['LEHMUS_API_KEY'], 'base_url': os.environ['LEHMUS_BASE_URL']}
    if api == 'responses':
        return OpenAIChatClient(**settings)
    return OpenAIChatCompletionClient(**settings)


async def run_check(api, model):
    tools = MaintenanceTools(CASE, open_db(':memory:'))  # a table that disappears afterwards
    # Lehmus does not support previous_response_id, so the Responses API has to send the whole conversation
    option_dic = {'store': False} if api == 'responses' else {}
    agent = Agent(client=make_client(api, model), instructions=INSTRUCTION, tools=[tools.get_maintenance_history],
                  default_options=option_dic)
    response = await agent.run(QUESTION)
    return response.text, tools.call_list


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Lehmus check for Microsoft Agent Framework')
    parser.add_argument('--api', choices=['responses', 'chat'], default='responses',
                        help='responses: the Responses API, chat: the Chat Completions API')
    parser.add_argument('--model', help='a Lehmus model id; LEHMUS_MODEL in .env if not given')
    args = parser.parse_args()

    load_dotenv(AGENT_DIR / '.env', override=True)
    missing_list = [name for name in ('LEHMUS_API_KEY', 'LEHMUS_BASE_URL', 'LEHMUS_MODEL') if not os.getenv(name)]
    if missing_list:
        sys.exit(f'missing in maintenance_agent/.env: {", ".join(missing_list)} (copy .env.example to .env)')
    model = args.model or os.environ['LEHMUS_MODEL']

    print(f'>>>>>>>> Lehmus check: {args.api} API, model {model} <<<<<<<<')
    start_time = time.perf_counter()
    try:
        answer, call_list = asyncio.run(run_check(args.api, model))
    # no VPN, a wrong key or a wrong model; only the error type is shown, so the key stays out of the output
    except Exception as error:
        sys.exit(f'failed: {type(error).__name__} (HTTP {getattr(error, "status_code", "n/a")}), '
                 'check the VPN and maintenance_agent/.env')

    tool_called = any(call['tool'] == 'get_maintenance_history' for call in call_list)
    print(f'answer:\n{answer}\n')
    print(f'tool calls: {[call["tool"] for call in call_list]}')
    print(f'time: {time.perf_counter() - start_time:.1f} s')
    print(f'tool called: {tool_called}')
    print(f'answer uses the tool result ({EXPECTED_DAYS} days for comp1): {EXPECTED_DAYS in answer}')
    if not (tool_called and EXPECTED_DAYS in answer):
        sys.exit('LEHMUS CHECK FAILED')
    print('LEHMUS CHECK PASSED')
