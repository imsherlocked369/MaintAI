
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT.parent))

from diagnostic_agent.config.llm_config import (
    get_llm_client,
    get_model_id
)


def main():

    print("=" * 60)
    print("MaintAI - Lehmus AI Connection Test")
    print("=" * 60)

    try:

        client = get_llm_client()
        model_id = get_model_id()

        print(f"Model ID: {model_id}")
        print("Sending request to Lehmus AI...")

        start = time.perf_counter()

        response = client.responses.create(
            model=model_id,
            input=(
                "You are a predictive maintenance "
                "assistant called MaintAI. "
                "Introduce yourself in one short sentence."
            )
        )

        elapsed = time.perf_counter() - start

        output = response.output_text

        if not output or not output.strip():
            raise ValueError("Model returned no text.")

        print("\nLLM RESPONSE:")
        print(output)

        print(f"\nResponse time: {elapsed:.2f} seconds")

        print("\n" + "=" * 60)
        print("LEHMUS AI CONNECTION SUCCESSFUL")
        print("=" * 60)

    except Exception as error:

        print("\nCONNECTION TEST FAILED")
        print(f"Error type: {type(error).__name__}")
        print(f"HTTP status: {getattr(error, 'status_code', 'N/A')}")

        sys.exit(1)


if __name__ == "__main__":
    main()
