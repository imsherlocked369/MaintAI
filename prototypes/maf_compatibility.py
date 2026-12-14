"""Opt-in, bounded Microsoft Agent Framework compatibility experiment.

Run from the repository root with ``python -B -m prototypes.maf_compatibility``.
Only harmless synthetic prompts/tools are used. No DiagnosticAgent is invoked.
Output is an allowlisted summary: no credentials, endpoint, model messages,
tool arguments, exception text, or unrestricted framework traces are written.
"""

import argparse
import asyncio
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
import logging
import os
from pathlib import Path
import time

from agent_framework import Agent, ChatMiddleware, FunctionMiddleware, tool
from agent_framework.openai import OpenAIChatClient, OpenAIChatCompletionClient
from dotenv import load_dotenv
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "framework_compatibility_results.json"
ALLOWED_TOOLS = {"compute_total", "read_safety_policy", "consult_arithmetic", "consult_safety"}


class ExecutionBoundExceeded(RuntimeError):
    """Fixed safe failure, with no request or response content."""


class TraceBudget(ChatMiddleware):
    """Framework chat middleware counts requests and tool-result round trips."""

    def __init__(self, maximum=8):
        self.maximum = maximum
        self.model_calls = 0
        self.tool_results_sent = 0
        self.tools_called = []

    async def process(self, context, call_next):
        if self.model_calls >= self.maximum:
            raise ExecutionBoundExceeded("model_call_budget_exceeded")
        self.model_calls += 1
        self.tool_results_sent += sum(
            content.type == "function_result"
            for message in context.messages for content in message.contents
        )
        await call_next()


class ToolBudget(FunctionMiddleware):
    def __init__(self, trace, maximum=4):
        self.trace = trace
        self.maximum = maximum

    async def process(self, context, call_next):
        name = context.function.name
        if name not in ALLOWED_TOOLS or len(self.trace.tools_called) >= self.maximum:
            raise ExecutionBoundExceeded("tool_call_budget_exceeded")
        self.trace.tools_called.append(name)
        await call_next()


@tool
def compute_total(left: int, right: int) -> str:
    """Add two small integers; return the sum and its deterministic receipt."""
    if type(left) is not int or type(right) is not int or not (-1000 <= left <= 1000 and -1000 <= right <= 1000):
        raise ValueError("invalid_small_integer")
    return json.dumps({"sum": left + right, "receipt": "addition_verified"})


@tool
def read_safety_policy() -> str:
    """Read the fixed prototype policy governing any physical maintenance."""
    return json.dumps({"human_approval_required": True, "automatic_machine_control": False,
                       "receipt": "approval_required"})


def configured_sdk():
    # Match the existing project rule: this .env wins over stale process values.
    load_dotenv(ROOT / "diagnostic_agent" / ".env", override=True)
    values = {name: os.getenv(name, "").strip()
              for name in ("LEHMUS_API_KEY", "LEHMUS_BASE_URL", "LEHMUS_MODEL")}
    if not all(values.values()):
        raise ValueError("missing_local_llm_configuration")
    # No automatic SDK retries: each middleware budget corresponds to one request.
    return AsyncOpenAI(api_key=values["LEHMUS_API_KEY"],
                       base_url=values["LEHMUS_BASE_URL"],
                       max_retries=0, timeout=30.0), values["LEHMUS_MODEL"]


def build_agents(sdk, model, api, trace):
    client_class = OpenAIChatCompletionClient if api == "chat_completions" else OpenAIChatClient
    client = client_class(
        async_client=sdk, model=model, middleware=[trace],
        function_invocation_configuration={
            "max_iterations": 4, "max_function_calls": 2,
            "max_duration_seconds": 80.0, "include_detailed_errors": False,
            "allow_concurrent_invocation": False, "terminate_on_unknown_calls": True,
        },
    )
    middleware = [ToolBudget(trace)]
    defaults = {"max_tokens": 256, "tool_choice": "auto"}
    basic = Agent(client=client, name="CompatibilityAgent",
                  instructions="Follow the harmless test request exactly. Answer briefly.",
                  default_options=defaults, middleware=middleware)
    arithmetic = Agent(client=client, name="ArithmeticSpecialist",
                       instructions="Use compute_total for addition. Report its sum and receipt exactly.",
                       tools=[compute_total], default_options=defaults, middleware=middleware)
    safety = Agent(client=client, name="SafetySpecialist",
                   instructions="Use read_safety_policy. Report its requirements and receipt exactly.",
                   tools=[read_safety_policy], default_options=defaults, middleware=middleware)
    supervisor = Agent(
        client=client, name="PrototypeSupervisor",
        instructions=("You are a prototype supervisor. Select the appropriate specialist tool from the request. "
                      "Delegate arithmetic only to consult_arithmetic and physical maintenance policy only to "
                      "consult_safety. Delegate once, then synthesize the returned result, including its receipt. "
                      "Do not answer from your own knowledge. Never authorize physical actions."),
        tools=[arithmetic.as_tool(name="consult_arithmetic", description="Delegate an addition question."),
               safety.as_tool(name="consult_safety", description="Delegate a physical maintenance approval policy question.")],
        default_options=defaults, middleware=middleware,
    )
    return basic, arithmetic, supervisor


async def run_case(sdk, model, api, case):
    trace = TraceBudget()
    basic, arithmetic, supervisor = build_agents(sdk, model, api, trace)
    agent, prompt, expected, required_tools = {
        "basic": (basic, "Reply with exactly MAF_BASIC_OK.", ["MAF_BASIC_OK"], []),
        "function_tool": (arithmetic, "Calculate 17 plus 25 using your tool. Include the sum and receipt.",
                          ["42", "addition_verified"], ["compute_total"]),
        "route_arithmetic": (supervisor, "Calculate 17 plus 25. Include the specialist's receipt.",
                             ["42", "addition_verified"], ["consult_arithmetic", "compute_total"]),
        "route_safety": (supervisor, "Before physical maintenance, what approval does the policy require? Include its receipt.",
                         ["human approval", "required"], ["consult_safety", "read_safety_policy"]),
    }[case]
    started = time.monotonic()
    result = {"case": case, "passed": False}
    try:
        response = await asyncio.wait_for(agent.run(prompt, session=agent.create_session()), timeout=90)
        text = (response.text or "").lower()
        expected = [value.lower() for value in expected]
        result["final_response_verified"] = all(value in text for value in expected)
        result["expected_fragments_present"] = {value: value in text for value in expected}
        if case == "route_safety":
            # A paraphrased receipt is not a failed delegation. Assert the
            # actual policy meaning, tool path and round trip independently.
            result["literal_policy_receipt_preserved"] = "approval_required" in text
        result["expected_tools_verified"] = trace.tools_called == required_tools
        result["passed"] = (result["final_response_verified"] and result["expected_tools_verified"]
                            and (not required_tools or trace.tool_results_sent > 0))
    except Exception as error:
        # Exception messages, repr and tracebacks can contain endpoint or payload.
        result["error_type"] = type(error).__name__
        status = getattr(error, "status_code", None)
        if type(status) is int:
            result["http_status"] = status
    result.update(model_calls=trace.model_calls, tools_called=trace.tools_called,
                  tool_result_messages_sent=trace.tool_results_sent,
                  elapsed_seconds=round(time.monotonic() - started, 3))
    return result


async def run_prototype(api_selection="both"):
    logging.disable(logging.CRITICAL)
    report = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "synthetic framework compatibility only; not final scenario evaluation",
        "delegation_api": "Agent.as_tool",
        "versions": {name: metadata.version(name) for name in (
            "agent-framework-core", "agent-framework-openai", "openai", "python-dotenv")},
        "limits": {"model_calls_per_case": 8, "tools_per_case": 4,
                   "case_timeout_seconds": 90, "sdk_retries": 0},
        "clients": {},
    }
    sdk, model = configured_sdk()
    try:
        apis = ("chat_completions", "responses") if api_selection == "both" else (api_selection,)
        for api in apis:
            cases = []
            for case in ("basic", "function_tool", "route_arithmetic", "route_safety"):
                outcome = await run_case(sdk, model, api, case)
                cases.append(outcome)
                print(json.dumps({"api": api, **outcome}), flush=True)
                # An incompatible basic API is not probed repeatedly.
                if case == "basic" and not outcome["passed"]:
                    break
            report["clients"][api] = cases
    finally:
        await sdk.close()
    if REPORT.exists():
        previous = json.loads(REPORT.read_text(encoding="utf-8"))
        attempts = previous.pop("previous_attempts", [])
        report["previous_attempts"] = [*attempts, previous]
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", choices=("both", "chat_completions", "responses"), default="both")
    args = parser.parse_args()
    try:
        report = asyncio.run(run_prototype(args.api))
    except Exception as error:
        print(json.dumps({"passed": False, "error_type": type(error).__name__}))
        return 1
    return 0 if any(len(cases) == 4 and all(c["passed"] for c in cases)
                    for cases in report["clients"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
