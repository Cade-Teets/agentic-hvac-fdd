"""
memory.py — Agent Memory for RTU Diagnostic History
=====================================================
Layer 3: Memory — the agent remembers past reports per RTU.

How it works:
  - After every report, save_memory() stores a summary to a JSON file
  - At the start of the next run, load_memory() reads that file
  - Claude receives the memory as context before generating the report
  - Memory is stored per RTU in HVAC_Diagnostic_Agent/outputs/memory/

Memory file location:
  HVAC_Diagnostic_Agent/outputs/memory/{rtu_id}_memory.json
"""

import json
from pathlib import Path
from datetime import datetime


# Memory folder — inside agent outputs, never pushed to GitHub
MEMORY_DIR = Path(__file__).resolve().parents[2] / "HVAC_Diagnostic_Agent/outputs/memory"


def _ensure_memory_dir():
    """Creates memory folder if it doesn't exist."""
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)


def save_memory(rtu_id: str, event_id: str, report: str, evaluation: dict):
    """
    Saves a summary of the generated report to memory.
    Called after every successful report generation.

    Args:
        rtu_id:     RTU identifier, e.g. 'O25'
        event_id:   Event identifier, e.g. 'EVT-101'
        report:     The full diagnostic report text
        evaluation: The evaluation results dict from evaluate_report()
    """
    _ensure_memory_dir()

    memory_file = MEMORY_DIR / f"{rtu_id}_memory.json"

    # Load existing memory or start fresh
    if memory_file.exists():
        memory = json.loads(memory_file.read_text(encoding="utf-8"))
    else:
        memory = {
            "rtu_id": rtu_id,
            "total_reports": 0,
            "reports": []
        }

    # Extract key findings from the report for the memory summary
    detection_line = ""
    diagnosis_summary = ""

    lines = report.split("\n")
    in_detection  = False
    in_diagnosis  = False

    for line in lines:
        if "## DETECTION" in line or "DETECTION" == line.strip():
            in_detection  = True
            in_diagnosis  = False
            continue
        if "## DIAGNOSIS" in line or "DIAGNOSIS" == line.strip():
            in_detection  = False
            in_diagnosis  = True
            continue
        if "## RECOMMENDED" in line or "RECOMMENDED" in line:
            in_diagnosis  = False
            continue

        if in_detection and line.strip() and not line.startswith("#"):
            detection_line = line.strip()
            in_detection   = False

        if in_diagnosis and line.strip() and not line.startswith("#") and not line.startswith("⚠"):
            if not diagnosis_summary:
                diagnosis_summary = line.strip()

    # Build memory entry
    entry = {
        "event_id":         event_id,
        "timestamp":        datetime.now().isoformat(),
        "evaluation_passed": evaluation["passed"],
        "detection":        detection_line[:200] if detection_line else "Not extracted",
        "diagnosis_summary": diagnosis_summary[:300] if diagnosis_summary else "Not extracted",
        "missing_data":     evaluation.get("missing_sections", []),
        "forbidden_terms":  evaluation.get("forbidden_terms_found", []),
    }

    memory["reports"].append(entry)
    memory["total_reports"] = len(memory["reports"])

    # Save back to file
    memory_file.write_text(json.dumps(memory, indent=2), encoding="utf-8")
    print(f"  [MEMORY] Saved report for {rtu_id} — {memory['total_reports']} total reports on record")


def load_memory(rtu_id: str) -> str:
    """
    Loads memory for a specific RTU and returns it as a formatted string
    for Claude to read as context.

    Args:
        rtu_id: RTU identifier, e.g. 'O25'

    Returns:
        A formatted string summarizing past reports, or empty string if no memory exists.
    """
    memory_file = MEMORY_DIR / f"{rtu_id}_memory.json"

    if not memory_file.exists():
        return ""

    memory  = json.loads(memory_file.read_text(encoding="utf-8"))
    reports = memory.get("reports", [])

    if not reports:
        return ""

    lines = [
        f"AGENT MEMORY — RTU {rtu_id}",
        f"Total diagnostic reports generated for this unit: {memory['total_reports']}",
        ""
    ]

    # Show last 5 reports only to keep context concise
    recent = reports[-5:]

    for entry in recent:
        status = "✅ Passed" if entry["evaluation_passed"] else "⚠ Had issues"
        lines.append(
            f"  {entry['event_id']} | {entry['timestamp'][:10]} | {status}"
        )
        if entry["detection"]:
            lines.append(f"    Detection: {entry['detection']}")
        if entry["diagnosis_summary"]:
            lines.append(f"    Diagnosis: {entry['diagnosis_summary']}")
        lines.append("")

    # Pattern note
    passed_count = sum(1 for r in reports if r["evaluation_passed"])
    lines.append(
        f"Pattern note: {passed_count} of {len(reports)} reports passed evaluation on first attempt."
    )

    return "\n".join(lines)


def get_memory_summary(rtu_id: str) -> dict:
    """
    Returns raw memory data for an RTU.
    Used by tools.py if needed for fleet-level analysis.
    """
    memory_file = MEMORY_DIR / f"{rtu_id}_memory.json"

    if not memory_file.exists():
        return {"rtu_id": rtu_id, "total_reports": 0, "reports": []}

    return json.loads(memory_file.read_text(encoding="utf-8"))