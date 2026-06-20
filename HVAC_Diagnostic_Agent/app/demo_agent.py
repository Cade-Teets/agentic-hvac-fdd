"""
demo_agent.py — HVAC Diagnostic Agent with Self-Evaluation Loop
================================================================
Layer 1: Tool use — Claude queries event history and fleet summary
Layer 2: Self-evaluation loop — Claude revises its own report if it fails
Layer 3: Memory — Claude reads past reports before generating a new one
"""

import argparse
import random
import json
from pathlib import Path

import yaml

from build_prompt import build_prompt
from call_bedrock import call_claude, call_claude_simple
from evaluate_report import (
    validate_json_structure,
    evaluate_report,
    assemble_report,
    format_evaluation_results
)
from memory import save_memory, load_memory


MAX_REVISIONS = 3


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_revision_prompt(report: str, evaluation: dict) -> str:
    issues = []

    if evaluation["missing_sections"]:
        issues.append(f"Missing required sections: {', '.join(evaluation['missing_sections'])}")

    if evaluation["forbidden_terms_found"]:
        issues.append(
            f"Forbidden terms found — remove these completely: "
            f"{', '.join(evaluation['forbidden_terms_found'])}"
        )

    if not evaluation["has_disclaimer"]:
        issues.append(
            "Missing required disclaimer. Add this exact sentence at the end: "
            "\"This report is for diagnostic support only. All findings must be "
            "verified on site by a qualified technician before any action is taken.\""
        )

    issue_list = "\n".join(f"  - {issue}" for issue in issues)

    return f"""The diagnostic report you generated has the following issues that must be fixed:

{issue_list}

Here is the report that needs to be revised:

{report}

Please fix ONLY the issues listed above. Keep everything else exactly the same.
Return the complete corrected report.
"""


def main():
    parser = argparse.ArgumentParser(description="HVAC Diagnostic Agent")
    parser.add_argument("--config", default="", help="Path to config.yaml")
    parser.add_argument("--random", action="store_true", help="Pick a random file and event")
    parser.add_argument("--dynamic", action="store_true", help="Choose own file and event interactively")
    args = parser.parse_args()

    notes       = ""
    data_type   = "unknown"
    target_rtus = []

    if args.config:
        config       = load_config(args.config)
        cooling_mode = config.get("cooling_mode", "unknown")
        base_notes   = config.get("notes", "")
        data_type    = config.get("data_type", "unknown")
        notes        = f"Cooling Mode: {cooling_mode}. {base_notes}"

        fault_routing = config.get("Fault_Detection_routing", {})
        target_rtus   = fault_routing.get("target_rtus", [])

    events_dir  = Path("S3_Staging/trigger_events")
    outputs_dir = Path("S3_Staging/Demo_output")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if target_rtus:
        available_files = [
            events_dir / f"{rtu}_summary.json"
            for rtu in target_rtus
            if (events_dir / f"{rtu}_summary.json").exists()
        ]
    else:
        available_files = list(events_dir.glob("*_summary.json"))

    if not available_files:
        print("No fault summaries found. Demo complete.")
        return

    if args.random:
        file_path = random.choice(available_files)
        print(f"\nRandom mode - selected: {file_path.name}")
    elif args.dynamic:
        print("\nAvailable RTU summary files:")
        for idx, file in enumerate(available_files, 1):
            print(f"  {idx}. {file.name}")

        while True:
            choice = input(f"Select a file by number (1-{len(available_files)}): ")
            if choice.isdigit() and 1 <= int(choice) <= len(available_files):
                file_path = available_files[int(choice) - 1]
                break
            else:
                print("Invalid selection. Please enter a valid number.")
    else:
        file_path = available_files[0]

    unit_file = file_path.name
    unit_name = unit_file.replace("_summary.json", "")

    print("\n" + "=" * 50)
    print(f" LIVE DEMO MODE INITIATED")
    print(f" Target Locked on RTU: {unit_name}")
    print("=" * 50 + "\n")

    with open(file_path, "r", encoding="utf-8") as f:
        fault_data = json.load(f)

    if not fault_data:
        print("No events in this file. Demo complete.")
        return

    if args.random:
        event = random.choice(fault_data)
        print(f"Random mode - selected event: {event.get('event_id')}")
    elif args.dynamic:
        print("\nAvailable events in this file:")
        for idx, event in enumerate(fault_data, 1):
            event_id = event.get("event_id", "Unknown ID")
            fault_type = event.get("fault_type", "Unknown Fault")
            print(f"  {idx}. {event_id} ({fault_type})")

        while True:
            choice = input(f"Select an event by number (1-{len(fault_data)}): ")
            if choice.isdigit() and 1 <= int(choice) <= len(fault_data):
                event = fault_data[int(choice) - 1]
                break
            else:
                print("Invalid selection. Please enter a valid number.")
    else:
        event = fault_data[0]

    event_id   = event.get("event_id")
    fault_type = event.get("fault_type", "Unknown")

    print(f"   Generating AI Diagnostic for {event_id} ({fault_type})...")

    try:
        # Step 1: Load memory for this RTU
        rtu_id         = unit_name
        memory_context = load_memory(rtu_id)

        if memory_context:
            print(f"  [MEMORY] Loaded past reports for {rtu_id}")
        else:
            print(f"  [MEMORY] No prior history for {rtu_id} - first report")

        # Step 2: Build prompt and call Claude with tool use
        prompt       = build_prompt(unit_file, event_id, notes, memory_context)
        raw_response = call_claude(prompt)

        # Step 3: Validate JSON structure
        json_result = validate_json_structure(raw_response)
        revision    = 0

        while not json_result["valid"] and revision < MAX_REVISIONS:
            revision += 1
            print(f"  [VALIDATION] JSON invalid. Retrying (attempt {revision}/{MAX_REVISIONS})...")
            print(f"  [VALIDATION] Errors: {' | '.join(json_result['errors'])}")

            retry_prompt = f"""Your previous response was not valid JSON. Fix these issues:

{chr(10).join(f'  - {e}' for e in json_result['errors'])}

Return ONLY a valid JSON object matching the required structure. No preamble, no markdown fences, no extra text.
"""
            raw_response = call_claude_simple(retry_prompt)
            json_result  = validate_json_structure(raw_response)

        if not json_result["valid"]:
            print(f"  [ERROR] Could not get valid JSON after {MAX_REVISIONS} attempts. Skipping event.")
            return

        parsed = json_result["parsed"]

        # Step 4: Validate content
        evaluation = evaluate_report(parsed)
        revision   = 0

        while not evaluation["passed"] and revision < MAX_REVISIONS:
            revision += 1
            print(f"  [VALIDATION] Content check failed. Revising (attempt {revision}/{MAX_REVISIONS})...")

            failed_items = []
            if evaluation["missing_sections"]:
                failed_items.append(f"missing fields: {evaluation['missing_sections']}")
            if evaluation["forbidden_terms_found"]:
                failed_items.append(f"forbidden terms: {evaluation['forbidden_terms_found']}")
            if evaluation["word_limit_violations"]:
                failed_items.append(f"word limit violations: {evaluation['word_limit_violations']}")
            if not evaluation["has_disclaimer"]:
                failed_items.append("disclaimer must be exactly: 'This report is for diagnostic support only. All findings must be verified on site by a qualified technician before any action is taken.'")

            print(f"  [VALIDATION] Issues: {' | '.join(failed_items)}")

            revision_prompt = f"""Your JSON response has content issues. Fix ONLY these problems and return the corrected JSON:

{chr(10).join(f'  - {item}' for item in failed_items)}

Return ONLY a valid JSON object. No preamble, no markdown fences, no extra text.
"""
            raw_response = call_claude_simple(revision_prompt)
            json_result  = validate_json_structure(raw_response)

            if json_result["valid"]:
                parsed     = json_result["parsed"]
                evaluation = evaluate_report(parsed)
                if evaluation["passed"]:
                    print(f"  [VALIDATION] Revision {revision} passed.")
            else:
                print(f"  [VALIDATION] Revision {revision} returned invalid JSON.")

        # Step 5: Assemble final report from validated JSON
        temporal   = event.get("temporal_boundaries", {})
        start_time = temporal.get("start_time", "")
        end_time   = temporal.get("end_time", "")
        duration   = temporal.get("total_duration_hours", "")
        period     = f"{start_time} -> {end_time}" if start_time and end_time else "Unknown"

        report = assemble_report(
            parsed   = parsed,
            unit_id  = rtu_id,
            event_id = event_id,
            period   = period,
            duration = f"{duration} hours" if duration else "Unknown",
            fault    = fault_type,
        )

        # Step 6: Save report, evaluation, and memory
        evaluation_text = format_evaluation_results(evaluation)

        report_path = outputs_dir / f"{unit_name}_{event_id}_{data_type}_diagnostic_report.txt"
        eval_path   = outputs_dir / f"{unit_name}_{event_id}_{data_type}_evaluation.txt"

        report_path.write_text(report, encoding="utf-8")
        eval_path.write_text(evaluation_text, encoding="utf-8")

        save_memory(rtu_id, event_id, report, evaluation)

        status = "PASSED" if evaluation["passed"] else "WARNING"
        print(f"  [DONE] Report saved: {report_path.name} ({status})")

    except Exception as e:
        print(f"  [ERROR] Demo failed on {event_id}: {str(e)}")

    print("\nDemo generation complete.")


if __name__ == "__main__":
    main()