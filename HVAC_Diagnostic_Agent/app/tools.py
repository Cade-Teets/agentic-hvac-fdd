"""
tools.py — Agent Tool Definitions and Implementations
=======================================================
Defines the two tools Claude can call during diagnostic reasoning:

  1. get_event_history  — retrieves all past events for a specific RTU
  2. get_fleet_summary  — compares all RTUs in the fleet

Claude decides when to call these based on the event data.
The tool use loop in call_bedrock.py executes them and sends results back.
"""

import json
from pathlib import Path


# Path to trigger events folder — works from any directory
EVENTS_DIR = Path(__file__).resolve().parents[2] / "S3_Staging/trigger_events"


# ══════════════════════════════════════════════════════════════════
# TOOL DEFINITIONS — sent to Bedrock so Claude knows what's available
# ══════════════════════════════════════════════════════════════════

TOOL_DEFINITIONS = [
    {
        "toolSpec": {
            "name": "get_event_history",
            "description": (
                "Retrieves all past fault events for a specific RTU from the event summary files. "
                "Use this to understand if the current event is part of a recurring pattern, "
                "or to compare current sensor readings against historical values for the same unit."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "rtu_id": {
                            "type": "string",
                            "description": "The RTU identifier, e.g. 'O25' or 'O40'"
                        }
                    },
                    "required": ["rtu_id"]
                }
            }
        }
    },
    {
        "toolSpec": {
            "name": "get_fleet_summary",
            "description": (
                "Retrieves a summary of fault events across all RTUs in the fleet. "
                "Use this to compare the current RTU against others and identify "
                "whether the pattern is isolated to one unit or fleet-wide."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {}
                }
            }
        }
    }
]


# ══════════════════════════════════════════════════════════════════
# TOOL IMPLEMENTATIONS
# ══════════════════════════════════════════════════════════════════

def get_event_history(rtu_id: str) -> str:
    """
    Returns all past events for a specific RTU.
    Includes key sensor readings for each event so Claude can spot patterns.
    """
    json_file = EVENTS_DIR / f"{rtu_id}_summary.json"

    if not json_file.exists():
        return f"No event history found for RTU {rtu_id}."

    events = json.loads(json_file.read_text(encoding="utf-8"))

    if not events:
        return f"No events found for RTU {rtu_id}."

    lines = [f"Event history for RTU {rtu_id} — {len(events)} events total:\n"]

    for event in events:
        event_id  = event.get("event_id", "Unknown")
        temporal  = event.get("temporal_boundaries", {})
        start     = temporal.get("start_time", "Unknown")
        duration  = temporal.get("total_duration_hours", "Unknown")
        fault     = event.get("fault_type", "Not labeled")
        sensors   = event.get("raw_sensor_vital_signs", {})

        sat   = sensors.get("supply_air_temp_mean_F", "N/A")
        zone  = sensors.get("zone_temp_mean_F", "N/A")
        oat   = sensors.get("outside_air_temp_mean_F", "N/A")
        s1    = sensors.get("stage_1_active_pct", "N/A")
        s2    = sensors.get("stage_2_active_pct", "N/A")

        # Flag events where SAT was above the 55°F discharge target
        sat_flag = ""
        if isinstance(sat, (int, float)) and sat > 55:
            sat_flag = f" ⚠ SAT {sat - 55:.1f}°F above target"

        lines.append(
            f"  {event_id} | {start} | {duration} hrs | Fault: {fault} | "
            f"SAT: {sat}°F{sat_flag} | Zone: {zone}°F | OAT: {oat}°F | "
            f"Stage1: {s1}% | Stage2: {s2}%"
        )

    # Add pattern summary
    sat_values = [
        e.get("raw_sensor_vital_signs", {}).get("supply_air_temp_mean_F")
        for e in events
        if isinstance(e.get("raw_sensor_vital_signs", {}).get("supply_air_temp_mean_F"), (int, float))
    ]

    if sat_values:
        above_target = sum(1 for s in sat_values if s > 55)
        avg_sat = sum(sat_values) / len(sat_values)
        lines.append(
            f"\nPattern summary: {above_target} of {len(sat_values)} events had SAT above the 55°F target. "
            f"Average SAT across all events: {avg_sat:.1f}°F."
        )

    return "\n".join(lines)


def get_fleet_summary() -> str:
    """
    Returns a summary of all RTUs and their event counts.
    Helps Claude determine whether the pattern is isolated or fleet-wide.
    """
    json_files = list(EVENTS_DIR.glob("*_summary.json"))

    if not json_files:
        return "No fleet data available in trigger_events folder."

    lines = [f"Fleet summary — {len(json_files)} RTU(s) monitored:\n"]

    for json_file in sorted(json_files):
        rtu_id = json_file.stem.replace("_summary", "")
        events = json.loads(json_file.read_text(encoding="utf-8"))

        if not events:
            lines.append(f"  {rtu_id}: No events recorded")
            continue

        sat_values = [
            e.get("raw_sensor_vital_signs", {}).get("supply_air_temp_mean_F")
            for e in events
            if isinstance(e.get("raw_sensor_vital_signs", {}).get("supply_air_temp_mean_F"), (int, float))
        ]

        avg_sat      = sum(sat_values) / len(sat_values) if sat_values else None
        above_target = sum(1 for s in sat_values if s > 55) if sat_values else 0

        avg_sat_str = f"{avg_sat:.1f}°F" if avg_sat is not None else "N/A"
        sat_flag    = " ⚠ Recurring elevated SAT" if above_target > len(sat_values) // 2 else ""

        lines.append(
            f"  {rtu_id}: {len(events)} events | "
            f"Avg SAT: {avg_sat_str}{sat_flag} | "
            f"Events above 55°F target: {above_target}/{len(sat_values)}"
        )

    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════
# TOOL ROUTER — called by call_bedrock.py when Claude uses a tool
# ══════════════════════════════════════════════════════════════════

def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Routes Claude's tool call to the correct function."""
    if tool_name == "get_event_history":
        return get_event_history(tool_input.get("rtu_id", ""))
    elif tool_name == "get_fleet_summary":
        return get_fleet_summary()
    else:
        return f"Unknown tool: {tool_name}. Available tools: get_event_history, get_fleet_summary."