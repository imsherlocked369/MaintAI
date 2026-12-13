
from pathlib import Path
import sys
import json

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
        "name": "get_machine_status",
        "description": (
            "Retrieve the current sensor readings "
            "and metadata of the assigned machine."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False
        }
    }
]


def main():

    print("=" * 60)
    print("MaintAI - Function Calling Test")
    print("=" * 60)

    client = get_llm_client()
    model_id = get_model_id()

    conversation = [
        {
            "role": "user",
            "content": (
                "Retrieve the current sensor readings "
                "of the assigned machine using the "
                "available tool. Do not invent readings."
            )
        }
    ]

    print("\nSending investigation request...")

    response = client.responses.create(
        model=model_id,
        input=conversation,
        tools=TOOLS,
        tool_choice="auto"
    )

    conversation.extend(response.output)

    tool_calls = [
        item for item in response.output
        if item.type == "function_call"
    ]

    if not tool_calls:
        print("\nNo function call was generated.")
        print(response.output_text)
        return

    for item in tool_calls:

        if item.name != "get_machine_status":
            raise ValueError("Unexpected tool name.")

        arguments = json.loads(item.arguments)

        if arguments != {}:
            raise ValueError("Unexpected tool arguments.")

        print(f"\nTOOL SELECTED: {item.name}")
        print(f"Machine ID: {MACHINE_ID}")
        print(f"Timestamp: {TIMESTAMP}")

        result = get_machine_status(
            machine_id=MACHINE_ID,
            timestamp=TIMESTAMP,
            as_of=TIMESTAMP
        )

        print("\nTOOL RESULT:")
        print(json.dumps(result, indent=2, default=str))

        conversation.append({
            "type": "function_call_output",
            "call_id": item.call_id,
            "output": json.dumps(result, default=str)
        })

    final_response = client.responses.create(
        model=model_id,
        input=conversation,
        tools=TOOLS,
        tool_choice="none"
    )

    print("\nFINAL LLM RESPONSE:")
    print(final_response.output_text)

    if (
        result.get("status") == "success"
        and final_response.output_text.strip()
    ):
        print("\n" + "=" * 60)
        print("FUNCTION CALLING TEST SUCCESSFUL")
        print("=" * 60)
    else:
        print("\nFunction calling test incomplete.")


if __name__ == "__main__":
    main()
