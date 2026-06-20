from pathlib import Path
from build_prompt import build_prompt


# Main project folder: HVAC_Diagnostic_LLM/
BASE_DIR = Path(__file__).resolve().parents[1]


def main():
    # Test event used only to check that prompt building works.
    unit_file = "O25_summary.json"
    event_id = "EVT-106"

    # Make sure the outputs folder exists.
    outputs_dir = BASE_DIR / "outputs"
    outputs_dir.mkdir(exist_ok=True)

    # Build the prompt but do not call Claude yet.
    prompt = build_prompt(unit_file, event_id)

    # Save the prompt so we can review it before sending it to Bedrock.
    output_path = outputs_dir / "test_prompt.txt"
    output_path.write_text(prompt, encoding="utf-8")

    print("Prompt created successfully.")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()