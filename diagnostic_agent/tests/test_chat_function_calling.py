
from pathlib import Path
import sys
import json
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from diagnostic_agent.config.llm_config import (
    get_llm_client,
    get_model_id
)

from diagnostic_agent.tools.sensor_tools import get_machine_status


MACHINE_ID = 25
TIMESTAMP = "2015-11-15 10:00:00"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_machine_status",
            "description": (
                "Retrieve current sensor readings "
                "and metadata of the assigned machine."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    }
]


def main():

    print("=" * 60)
    print("MaintAI - Chat Completions Function Calling Test")
    print("=" * 60)

    client = get_llm_client()
    model_id = get_model_id()

    start = time.perf_counter()

    messages = [
        {
            "role": "system",
            "content": (
                "You are a predictive maintenance assistant. "
                "Use the available tool when machine data "
                "is requested. Never invent sensor readings."
            )
        },
        {
            "role": "user",
            "content": (
                "Retrieve the assigned machine's current "
                "sensor readings using the available tool "
                "and summarize the findings."
            )
        }
    ]

    try:

        print("\nSTAGE 1: Requesting tool selection...")

        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto"
        )

        assistant_message = response.choices[0].message

        tool_calls = assistant_message.tool_calls

        if not tool_calls:
            raise RuntimeError(
                "The model did not select a tool."
            )

        messages.append({
            "role": "assistant",
            "content": assistant_message.content,
            "tool_calls": [
                call.model_dump()
                for call in tool_calls
            ]
        })

        print("\nSTAGE 2: Executing diagnostic tool...")

        for call in tool_calls:

            if call.function.name != "get_machine_status":
                raise ValueError("Unexpected tool name.")

            arguments = json.loads(
                call.function.arguments
            )

            if arguments != {}:
                raise ValueError("Unexpected tool arguments.")

            print(f"\nTOOL SELECTED: {call.function.name}")

            result = get_machine_status(
                machine_id=MACHINE_ID,
                timestamp=TIMESTAMP,
                as_of=TIMESTAMP
            )

            print("\nTOOL RESULT:")
            print(json.dumps(result, indent=2, default=str))

            if result.get("status") != "success":
                raise RuntimeError("Tool execution failed.")

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, default=str)
            })

        print("\nSTAGE 3: Returning results to LLM...")

        final_response = client.chat.completions.create(
            model=model_id,
            messages=messages
        )

        final_text = final_response.choices[0].message.content

        if not final_text or not final_text.strip():
            raise RuntimeError("No final response generated.")

        print("\nFINAL LLM RESPONSE:")
        print(final_text)

        elapsed = time.perf_counter() - start

        print(f"\nTotal execution time: {elapsed:.2f} seconds")

        print("\n" + "=" * 60)
        print("CHAT FUNCTION CALLING TEST SUCCESSFUL")
        print("=" * 60)

    except Exception as error:

        print("\nFUNCTION CALLING TEST FAILED")
        print(f"Error type: {type(error).__name__}")
        print(
            f"HTTP status: "
            f"{getattr(error, 'status_code', 'N/A')}"
        )

        sys.exit(1)


if __name__ == "__main__":
    main()
