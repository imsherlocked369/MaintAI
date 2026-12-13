
"""
MaintAI - Autonomous Diagnostic Agent

Evidence-based predictive maintenance investigations
using Lehmus AI, Chat Completions, and secure tool execution.
"""

from pathlib import Path
from copy import deepcopy
import sys
import json
import time

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from diagnostic_agent.config.llm_config import (
    get_llm_client,
    get_model_id
)

from diagnostic_agent.agents.diagnostic_prompt import (
    get_diagnostic_system_prompt
)

from diagnostic_agent.agents.diagnostic_tool_definitions import (
    get_diagnostic_tool_definitions
)

from diagnostic_agent.tools.tool_gateway import ToolGateway
from diagnostic_agent.agents.diagnostic_report import build_diagnostic_report
from diagnostic_agent.agents.diagnostic_validator import prepare_supervisor_handoff


# ============================================================
# 2. DIAGNOSTIC AGENT
# ============================================================

class DiagnosticAgent:

    def __init__(
        self,
        max_tool_calls=20,
        max_iterations=15,
        verbose=True
    ):

        if type(max_tool_calls) is not int:
            raise ValueError("Invalid tool call limit.")

        if type(max_iterations) is not int:
            raise ValueError("Invalid iteration limit.")

        if max_tool_calls < 1:
            raise ValueError("Tool call limit must be positive.")

        if max_iterations < 1:
            raise ValueError("Iteration limit must be positive.")

        self.client = get_llm_client()

        self.model_id = get_model_id()

        self.system_prompt = (
            get_diagnostic_system_prompt()
        )

        self.tool_definitions = (
            get_diagnostic_tool_definitions()
        )

        self.max_tool_calls = max_tool_calls

        self.max_iterations = max_iterations

        self.verbose = verbose


    # ========================================================
    # 3. CONSOLE LOGGING
    # ========================================================

    def _log(self, message):

        if self.verbose:
            print(message)


    # ========================================================
    # 4. INITIAL INVESTIGATION MESSAGES
    # ========================================================

    def _build_initial_messages(
        self,
        context,
        investigation_request
    ):

        context_text = json.dumps(
            context,
            indent=2,
            default=str
        )

        user_message = f"""
Conduct a predictive maintenance investigation.

TRUSTED INVESTIGATION CONTEXT:

{context_text}

INVESTIGATION REQUEST:

{investigation_request}

Use the available diagnostic tools to collect evidence.

Begin by assessing data quality and availability.

Adapt subsequent tool selection according to the
evidence returned during the investigation.

Do not invent missing information.

Produce an evidence-based diagnostic report suitable
for the Supervisor Agent.
"""

        return [

            {
                "role": "system",
                "content": self.system_prompt
            },

            {
                "role": "user",
                "content": user_message
            }
        ]


    # ========================================================
    # 5. TOKEN USAGE TRACKING
    # ========================================================

    def _update_token_usage(
        self,
        response,
        token_usage
    ):

        usage = getattr(
            response,
            "usage",
            None
        )

        if usage is None:

            token_usage["usage_available"] = False

            return

        for field in [

            "prompt_tokens",

            "completion_tokens",

            "total_tokens"

        ]:

            value = getattr(
                usage,
                field,
                None
            )

            if value is None:

                token_usage["usage_available"] = False

            else:

                token_usage[field] += int(value)


    # ========================================================
    # 6. REQUEST LLM RESPONSE
    # ========================================================

    def _request_llm(
        self,
        messages,
        token_usage,
        allow_tools=True
    ):

        if allow_tools:

            response = (
                self.client.chat.completions.create(

                    model=self.model_id,

                    messages=messages,

                    tools=self.tool_definitions,

                    tool_choice="auto"
                )
            )

        else:

            response = (
                self.client.chat.completions.create(

                    model=self.model_id,

                    messages=messages
                )
            )

        self._update_token_usage(
            response,
            token_usage
        )

        return response


    # ========================================================
    # 7. PROCESS A TOOL CALL
    # ========================================================

    def _execute_tool_call(
        self,
        call,
        gateway
    ):

        tool_name = call.function.name

        raw_arguments = call.function.arguments

        self._log(
            f"\n[TOOL SELECTED] {tool_name}"
        )

        try:

            arguments = json.loads(raw_arguments)

            if not isinstance(arguments, dict):

                raise ValueError(
                    "Tool arguments must be a JSON object."
                )

        except (json.JSONDecodeError, ValueError):

            arguments = None

            # Pass invalid arguments through the gateway
            # so the rejected attempt consumes call budget.

            result = gateway.execute(
                tool_name,
                ["invalid_json_arguments"]
            )

        else:

            self._log(
                "[ARGUMENTS] "
                + json.dumps(arguments)
            )

            result = gateway.execute(
                tool_name,
                arguments
            )

        status = result.get(
            "status",
            "unknown"
        )

        self._log(
            f"[TOOL STATUS] {status}"
        )

        if status != "success":

            self._log(
                "[TOOL ERROR] "
                + str(
                    result.get(
                        "error",
                        "Unknown tool error."
                    )
                )
            )

        return arguments, result


    # ========================================================
    # 8. EVIDENCE RECORDING
    # ========================================================

    def _build_evidence_record(
        self,
        evidence_number,
        iteration,
        tool_name,
        arguments,
        result
    ):

        return {

            "evidence_id": f"E{evidence_number:03d}",

            "iteration": iteration,

            "tool": tool_name,

            "arguments": deepcopy(arguments),

            "status": result.get("status"),

            "result": deepcopy(result)
        }


    # ========================================================
    # 9. CREATE TOOL RESPONSE MESSAGE
    # ========================================================

    def _build_tool_message(
        self,
        call,
        evidence
    ):

        payload = {

            "evidence_id": evidence["evidence_id"],

            "tool_result": evidence["result"]
        }

        return {

            "role": "tool",

            "tool_call_id": call.id,

            "content": json.dumps(
                payload,
                default=str
            )
        }


    # ========================================================
    # 10. FINAL REPORT WHEN EXECUTION LIMIT IS REACHED
    # ========================================================

    def _request_final_report(
        self,
        messages,
        token_usage,
        reason
    ):

        final_messages = list(messages)

        final_messages.append({

            "role": "user",

            "content": f"""
The investigation has reached its execution limit.

Reason: {reason}

Do not request additional tools.

Produce the final diagnostic report using only
the evidence collected so far.

Explicitly identify any missing evidence and
incomplete investigation steps.

Reference the evidence IDs where appropriate.

Do not invent sensor readings, risk scores,
operating ranges, measurement units or failure
mechanisms.
"""
        })

        response = self._request_llm(

            messages=final_messages,

            token_usage=token_usage,

            allow_tools=False
        )

        message = response.choices[0].message

        if message.tool_calls:

            raise RuntimeError(
                "Model requested tools during finalization."
            )

        final_text = message.content

        if not final_text or not final_text.strip():

            raise RuntimeError(
                "No final diagnostic report generated."
            )

        return final_text


    # ========================================================
    # 11. MAIN AUTONOMOUS INVESTIGATION
    # ========================================================

    def investigate(
        self,
        machine_id,
        simulation_time,
        investigation_request=(
            "Assess the machine for potential component "
            "failure risks within the next 24 hours."
        ),
        source_availability=None
    ):

        start_time = time.perf_counter()

        # Each investigation receives a separate gateway.

        gateway = ToolGateway(

            machine_id=machine_id,

            simulation_time=simulation_time,

            source_availability=source_availability,

            max_tool_calls=self.max_tool_calls
        )

        context = gateway.get_context()

        messages = self._build_initial_messages(

            context=context,

            investigation_request=investigation_request
        )

        evidence = []

        token_usage = {

            "prompt_tokens": 0,

            "completion_tokens": 0,

            "total_tokens": 0,

            "usage_available": True
        }

        final_report = None

        termination_reason = None

        agent_status = "incomplete"

        iterations_completed = 0

        llm_requests = 0

        error_information = None

        self._log("=" * 65)

        self._log(
            "MaintAI - Autonomous Diagnostic Agent"
        )

        self._log("=" * 65)

        self._log(
            f"Machine ID      : {machine_id}"
        )

        self._log(
            f"Simulation time : {simulation_time}"
        )

        self._log(
            f"Model ID        : {self.model_id}"
        )

        self._log(
            f"Max tool calls  : {self.max_tool_calls}"
        )

        self._log(
            f"Max iterations  : {self.max_iterations}"
        )

        try:

            for iteration in range(
                1,
                self.max_iterations + 1
            ):

                current_context = (
                    gateway.get_context()
                )

                remaining_calls = current_context[
                    "remaining_tool_calls"
                ]

                if remaining_calls <= 0:

                    termination_reason = (
                        "Tool call budget exhausted."
                    )

                    break

                iterations_completed = iteration

                self._log(
                    "\n" + "-" * 65
                )

                self._log(
                    f"INVESTIGATION ITERATION {iteration}"
                )

                self._log(
                    f"Remaining tool calls: {remaining_calls}"
                )

                self._log(
                    "-" * 65
                )

                # Update the agent with the current budget.

                messages.append({

                    "role": "user",

                    "content": (
                        "Application context update: "
                        f"{remaining_calls} tool calls remain. "
                        "Continue the investigation or "
                        "produce the final report if sufficient "
                        "evidence has been collected."
                    )
                })

                llm_requests += 1

                response = self._request_llm(

                    messages=messages,

                    token_usage=token_usage,

                    allow_tools=True
                )

                assistant_message = (
                    response.choices[0].message
                )

                tool_calls = (
                    assistant_message.tool_calls
                    or []
                )

                # --------------------------------------------
                # Agent requests additional diagnostic evidence
                # --------------------------------------------

                if tool_calls:

                    messages.append({

                        "role": "assistant",

                        "content": assistant_message.content,

                        "tool_calls": [

                            {

                                "id": call.id,

                                "type": "function",

                                "function": {

                                    "name": call.function.name,

                                    "arguments":
                                        call.function.arguments
                                }
                            }

                            for call in tool_calls
                        ]
                    })

                    for call in tool_calls:

                        arguments, result = (
                            self._execute_tool_call(

                                call=call,

                                gateway=gateway
                            )
                        )

                        evidence_record = (
                            self._build_evidence_record(

                                evidence_number=(
                                    len(evidence) + 1
                                ),

                                iteration=iteration,

                                tool_name=(
                                    call.function.name
                                ),

                                arguments=arguments,

                                result=result
                            )
                        )

                        evidence.append(
                            evidence_record
                        )

                        messages.append(

                            self._build_tool_message(

                                call=call,

                                evidence=evidence_record
                            )
                        )

                        self._log(

                            "[EVIDENCE RECORDED] "

                            + evidence_record["evidence_id"]
                        )

                # --------------------------------------------
                # Agent decides to complete the investigation
                # --------------------------------------------

                else:

                    final_text = (
                        assistant_message.content
                    )

                    if (
                        not final_text
                        or not final_text.strip()
                    ):

                        raise RuntimeError(
                            "Model returned neither tools "
                            "nor a diagnostic report."
                        )

                    final_report = final_text

                    termination_reason = (
                        "Agent produced a final report."
                    )

                    agent_status = "completed"

                    break

            # ------------------------------------------------
            # Handle bounded execution limits
            # ------------------------------------------------

            if final_report is None:

                if termination_reason is None:

                    termination_reason = (
                        "Maximum investigation "
                        "iterations reached."
                    )

                self._log(
                    "\n[EXECUTION LIMIT REACHED]"
                )

                self._log(termination_reason)

                llm_requests += 1

                final_report = (
                    self._request_final_report(

                        messages=messages,

                        token_usage=token_usage,

                        reason=termination_reason
                    )
                )

                agent_status = "limited"


            # ------------------------------------------------
            # Minimum evidence completeness checks
            # ------------------------------------------------

            successful_evidence = [

                item

                for item in evidence

                if item["status"] == "success"
            ]

            validation_results = [

                item["result"]

                for item in successful_evidence

                if item["tool"] == "validate_sensor_data"
            ]

            prediction_results = [

                item["result"]

                for item in successful_evidence

                if item["tool"] == "predict_failure"
            ]

            if not validation_results:

                agent_status = "incomplete"

                termination_reason += (
                    " No successful data quality assessment."
                )

            elif (
                validation_results[-1].get(
                    "prediction_allowed"
                ) is True
                and not prediction_results
            ):

                agent_status = "incomplete"

                termination_reason += (
                    " Prediction was permitted but "
                    "not successfully performed."
                )


        except Exception as error:

            agent_status = "error"

            termination_reason = (
                "Investigation interrupted by an error."
            )

            error_information = {

                "error_type": type(error).__name__,

                "http_status": getattr(
                    error,
                    "status_code",
                    None
                )
            }

            self._log(
                "\n[AGENT ERROR] "
                + type(error).__name__
            )

            self._log(
                f"HTTP status: "
                f"{error_information['http_status']}"
            )


        # ====================================================
        # 12. BUILD FINAL INVESTIGATION RESULT
        # ====================================================

        elapsed = round(
            time.perf_counter() - start_time,
            3
        )

        final_context = gateway.get_context()

        execution_history = (
            gateway.get_execution_history()
        )

        successful_tool_calls = sum(

            item["status"] == "success"

            for item in evidence
        )

        failed_tool_calls = sum(

            item["status"] != "success"

            for item in evidence
        )

        result = {

            "agent": "DiagnosticAgent",

            "status": agent_status,

            "report_validation_status": "not_validated",

            "model_id": self.model_id,

            "machine_id": machine_id,

            "simulation_time": final_context[
                "simulation_time"
            ],

            "investigation_request": investigation_request,

            "source_availability": final_context[
                "source_availability"
            ],

            "termination_reason": termination_reason,

            "diagnostic_report": final_report,

            "evidence": evidence,

            "execution_history": execution_history,

            "metrics": {

                "execution_time_seconds": elapsed,

                "iterations": iterations_completed,

                "llm_requests": llm_requests,

                "tool_calls_used": final_context[
                    "tool_calls_used"
                ],

                "tool_requests_observed": len(evidence),

                "successful_tool_calls":
                    successful_tool_calls,

                "failed_tool_calls":
                    failed_tool_calls,

                "remaining_tool_calls": final_context[
                    "remaining_tool_calls"
                ],

                "token_usage": token_usage
            },

            "error": error_information
        }

        self._log(
            "\n" + "=" * 65
        )

        self._log(
            "DIAGNOSTIC INVESTIGATION SUMMARY"
        )

        self._log("=" * 65)

        self._log(
            f"Status          : {agent_status}"
        )

        self._log(
            f"Iterations      : {iterations_completed}"
        )

        self._log(
            f"LLM requests    : {llm_requests}"
        )

        self._log(
            f"Successful tools: {successful_tool_calls}"
        )

        self._log(
            f"Failed tools    : {failed_tool_calls}"
        )

        self._log(
            f"Execution time  : {elapsed} seconds"
        )

        self._log(
            f"Termination     : {termination_reason}"
        )

        # Finalize only after the raw investigation has been recorded.
        # Never pass unrestricted LLM narrative as trusted findings.
        try:
            structured = build_diagnostic_report(result)
            handoff = prepare_supervisor_handoff(structured, result)
            validation = handoff["validation"]
            result["structured_report"] = structured
            result["report_validation"] = validation
            result["report_validation_status"] = (
                "structured_facts_validated"
                if validation["status"] == "valid" else "invalid"
            )
            result["supervisor_handoff"] = handoff
        except Exception as error:
            # Fail closed, preserving evidence for debugging.
            result["structured_report"] = None
            result["report_validation"] = None
            result["report_validation_status"] = "error"
            result["supervisor_handoff"] = {
                "status": "blocked",
                "reason": "Report finalization failed.",
                "error_type": type(error).__name__,
                "trusted_report": None,
                "human_approval_required": True
            }
        self._log("Report validation: " + result["report_validation_status"])
        self._log("Supervisor handoff: " + result["supervisor_handoff"]["status"])
        return result
