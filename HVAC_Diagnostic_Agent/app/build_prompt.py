"""
build_prompt.py — Agent-Driven Prompt Construction
====================================================
The agent writes its own prompt dynamically.
No external prompt file (reusable_diagnostic_prompt.txt) is required.

Pipeline:
  1. Read event JSON
  2. Validate schema
  3. Route to the right few-shot training example by fault type
  4. Compute sensor context flags
  5. Assemble and return the complete prompt
"""

import json
from pathlib import Path
from schema import validate_event_schema, format_schema_notes


# ══════════════════════════════════════════════════════════════════
# SECTION 1 — SYSTEM INSTRUCTIONS
# The agent's core rules, embedded directly. No external file.
# ══════════════════════════════════════════════════════════════════

_SYSTEM_INSTRUCTIONS = """
You are a diagnostic assistant for Carrier 48HC rooftop units (RTUs) installed across office buildings.
You generate structured cooling fault diagnostic reports for field technicians who do not have a data science background.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GROUNDING RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Use office RTU setpoints only:
  - Occupied cooling setpoint:   75°F
  - Occupied heating setpoint:   67°F
  - Unoccupied cooling setpoint: 82°F
  - Unoccupied heating setpoint: 62°F

Supply air temperature thresholds:
  - Target discharge temp: 55°F
  - Minimum allowed SAT:   50°F
  - Maximum allowed SAT:  120°F

Cooling lockout: applies when OAT is below 55°F.
  Do not diagnose lockout unless compressor status is also available.

Economizer: only apply the 28 BTU/lb enthalpy rule when actual enthalpy in BTU/lb is provided.
  Do not use outdoor_enthalpy_scaled as actual enthalpy.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SENSOR FIELD TRANSLATIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  zone_temp_mean_F            → zone temperature (indoor air)
  supply_air_temp_mean_F      → supply air temperature (discharge temp)
  outside_air_temp_mean_F     → outside air temperature (OAT)
  stage_1_active_pct          → Stage 1 active percentage
  stage_2_active_pct          → Stage 2 active percentage
  outside_zone_delta_scaled   → outdoor-to-zone temperature difference driver (detection signal only)
  zone_supply_delta_scaled    → zone-to-supply temperature difference driver (detection signal only)
  outdoor_enthalpy_scaled     → outdoor air enthalpy driver (detection signal only — NOT actual BTU/lb)
  coil_temp_delta_scaled      → coil temperature difference driver (detection signal only)

Scaled driver values explain why the event was flagged. They do not prove a root cause.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DO NOT OVER-DIAGNOSE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Never confirm a fault from averaged sensor values alone.
Never say:
  - confirmed compressor failure
  - confirmed refrigerant issue / undercharge / overcharge
  - confirmed staging failure / staging fault
  - confirmed economizer fault
  - confirmed sensor fault

If occupancy status is missing:
  State that the active setpoint and occupancy schedule must be checked in BMS.

If Stage 1 and Stage 2 data are missing:
  State: "Cooling stage status must be checked in BMS to confirm staging behavior."

If return air temperature is missing:
  State that true RTU delta-T cannot be confirmed from the event summary.

If compressor status is missing:
  Do not diagnose a cooling lockout fault.

If economizer damper position or actual enthalpy is missing:
  Do not confirm an economizer fault.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LANGUAGE RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Write in plain, direct language for field technicians.
Do NOT use: CatBoost, predict_proba, machine learning, model confidence, anomaly score, feature values, ML output.
Use instead:
  - "the detection tool flagged this unit"
  - "this unit was flagged for investigation"
  - "the system identified this event"
  - "this pattern may indicate a suspected cooling issue"
""".strip()


# ══════════════════════════════════════════════════════════════════
# SECTION 2 — OUTPUT FORMAT TEMPLATE
# Standardized report structure. Enforced every run.
# ══════════════════════════════════════════════════════════════════

_OUTPUT_FORMAT = """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
REQUIRED OUTPUT FORMAT — RETURN JSON ONLY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

You must return a single valid JSON object. No preamble, no explanation, no markdown — only the JSON object.

Return exactly this structure:

{
  "detection": "One sentence only. 30 words maximum. State what was flagged and the single most important sensor finding. Do NOT include unit ID or event ID — those are in the metadata.",
  "diagnosis": "100 words maximum. Main sensor pattern, BMS rule comparison, stage behavior if available, what the pattern may indicate. End with what cannot be confirmed. Do NOT confirm root cause.",
  "recommended_action": [
    "First action the technician should take",
    "Second action",
    "Third action",
    "Add more as needed — 90 words total maximum across all items"
  ],
  "missing_data": ["return air temperature", "compressor current", "occupancy status"],
  "disclaimer": "This report is for diagnostic support only. All findings must be verified on site by a qualified technician before any action is taken."
}

RULES:
- Return ONLY the JSON object — no text before or after it
- "detection" must be 30 words or fewer
- "diagnosis" must be 100 words or fewer
- "recommended_action" must be a list of strings — total 90 words or fewer across all items
- "missing_data" must be a list of strings — list every data point that is missing
- "disclaimer" must be exactly: "This report is for diagnostic support only. All findings must be verified on site by a qualified technician before any action is taken."
- Do NOT wrap the JSON in markdown code fences
""".strip()


# ══════════════════════════════════════════════════════════════════
# SECTION 3 — FEW-SHOT TRAINING EXAMPLES
# Agent selects the most relevant example by fault category.
# ══════════════════════════════════════════════════════════════════

_TRAINING_EXAMPLES = {

    "staging": """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TRAINING EXAMPLE — POSSIBLE STAGING ISSUE
Learn from this exact format and tone.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[Example Input]
Unit: O40 | Event: EVT-202 | Start: 2024-07-15 14:00 | End: 2024-07-15 18:00 | Duration: 4.0 hrs
zone_temp_mean_F: 77.8 | supply_air_temp_mean_F: 64.3 | outside_air_temp_mean_F: 88.2
stage_1_active_pct: 100 | stage_2_active_pct: 0
Top drivers: zone_supply_delta_scaled (high, 0.38), outside_zone_delta_scaled (high, 0.29)

[Ideal Response]

# Carrier 48HC RTU — Cooling Fault Diagnostic Report

| Field    | Value                              |
|----------|------------------------------------|
| Unit     | O40                                |
| Event    | EVT-202                            |
| Period   | 2024-07-15 14:00 → 2024-07-15 18:00|
| Duration | 4.0 hours                          |
| Fault    | Possible Staging Issue             |

---

## DETECTION
Stage 1 ran at 100% while Stage 2 showed no activity, and zone temperature remained 2.8°F above the occupied cooling setpoint throughout the event.

## DIAGNOSIS
Zone temperature averaged 77.8°F — above the 75°F occupied setpoint. Supply air temperature averaged 64.3°F, which is 9.3°F above the 55°F discharge target. Stage 1 was active at 100% but Stage 2 was not observed. This pattern may be consistent with a possible staging issue where the unit did not advance to full cooling capacity. Stage 2 command status and compressor response cannot be confirmed from this summary alone.

⚠ Missing data: return air temperature, compressor current, compressor status.

## RECOMMENDED ACTION
1. Check BMS for Stage 2 command and status — confirm whether Stage 2 was commanded on and responded.
2. Check compressor status and current or power draw if available.
3. Verify the active cooling setpoint and occupancy schedule in BMS.
4. Check supply air temperature live to confirm it remains above 55°F with Stage 1 only.
5. If Stage 2 did not respond, schedule a technician to inspect the compressor contactor and control wiring.

*This report is for diagnostic support only. All findings must be verified on site by a qualified technician before any action is taken.*
""",

    "cooling_performance": """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TRAINING EXAMPLE — COOLING PERFORMANCE ANOMALY
Learn from this exact format and tone.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[Example Input]
Unit: O25 | Event: EVT-100 | Start: 2024-06-10 13:00 | End: 2024-06-10 17:00 | Duration: 4.0 hrs
zone_temp_mean_F: 78.2 | supply_air_temp_mean_F: 68.1 | outside_air_temp_mean_F: 91.5
stage_1_active_pct: 100 | stage_2_active_pct: 88
Top drivers: zone_supply_delta_scaled (high, 0.42), outdoor_enthalpy_scaled (high, 0.31)

[Ideal Response]

# Carrier 48HC RTU — Cooling Fault Diagnostic Report

| Field    | Value                              |
|----------|------------------------------------|
| Unit     | O25                                |
| Event    | EVT-100                            |
| Period   | 2024-06-10 13:00 → 2024-06-10 17:00|
| Duration | 4.0 hours                          |
| Fault    | Suspected Cooling Performance Issue|

---

## DETECTION
Both cooling stages were active, yet supply air temperature averaged 68.1°F — 13.1°F above the 55°F discharge target — while zone temperature remained above the occupied setpoint.

## DIAGNOSIS
Zone temperature averaged 78.2°F — 3.2°F above the 75°F occupied cooling setpoint. Supply air temperature averaged 68.1°F despite both stages running, suggesting reduced cooling output. The zone-to-supply temperature difference was the top detection driver. Possible causes include restricted airflow, a coil issue, or low refrigerant charge. None of these can be confirmed from averaged sensor values alone.

⚠ Missing data: return air temperature, compressor current, economizer damper position.

## RECOMMENDED ACTION
1. Check live BMS for zone temperature and active cooling setpoint to confirm occupied demand.
2. Verify supply air temperature live — confirm it is above 55°F with both stages running.
3. Check Stage 1 and Stage 2 command and status points in BMS.
4. Check compressor current or power draw if available.
5. If both stages confirm running and SAT remains elevated, schedule a technician to inspect airflow, coil condition, and refrigerant charge.

*This report is for diagnostic support only. All findings must be verified on site by a qualified technician before any action is taken.*
""",

    "general": """
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TRAINING EXAMPLE — GENERAL COOLING ANOMALY
Learn from this exact format and tone.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[Example Input]
Unit: O25 | Event: EVT-106 | Start: 2024-02-05 21:00 | End: 2024-02-06 00:00 | Duration: 4.0 hrs
zone_temp_mean_F: 70.4 | supply_air_temp_mean_F: 67.4 | outside_air_temp_mean_F: 42.3
stage_1_active_pct: 100 | stage_2_active_pct: 75
Top drivers: zone_supply_delta_scaled (high, 0.35), coil_temp_delta_scaled (high, 0.28)

[Ideal Response]

# Carrier 48HC RTU — Cooling Fault Diagnostic Report

| Field    | Value                              |
|----------|------------------------------------|
| Unit     | O25                                |
| Event    | EVT-106                            |
| Period   | 2024-02-05 21:00 → 2024-02-06 00:00|
| Duration | 4.0 hours                          |
| Fault    | Suspected Cooling Anomaly          |

---

## DETECTION
Supply air temperature averaged 67.4°F — 12.4°F above the 55°F discharge target — with both stages active and OAT at 42.3°F, near the cooling lockout threshold.

## DIAGNOSIS
Zone temperature averaged 70.4°F — below the 75°F occupied cooling setpoint — so active cooling demand cannot be confirmed without checking occupancy in BMS. Supply air temperature averaged 67.4°F despite both stages running. OAT at 42.3°F is near the default 45°F cooling lockout threshold; verify whether lockout was active. The coil temperature difference was a top detection driver. No root cause can be confirmed from this summary.

⚠ Missing data: occupancy status, return air temperature, compressor current, economizer damper position.

## RECOMMENDED ACTION
1. Check the active cooling setpoint and occupancy schedule in BMS — confirm occupied or unoccupied mode during this event.
2. Check whether cooling lockout was active given the 42.3°F OAT (default threshold: 45°F).
3. Verify supply air temperature and zone temperature live in BMS.
4. Check Stage 1 and Stage 2 command and status points.
5. Check compressor current or power draw if available.

*This report is for diagnostic support only. All findings must be verified on site by a qualified technician before any action is taken.*
""",
}


# ══════════════════════════════════════════════════════════════════
# SECTION 4 — FAULT ROUTING LOGIC
# Agent selects training example and builds focus instruction.
# ══════════════════════════════════════════════════════════════════

def _select_training_example(fault_type: str) -> str:
    """Agent selects the most relevant few-shot example based on fault type."""
    f = fault_type.lower()
    if any(k in f for k in ["stage", "staging"]):
        return _TRAINING_EXAMPLES["staging"]
    elif any(k in f for k in ["cooling", "compressor", "refrigerant", "coil", "airflow", "fan"]):
        return _TRAINING_EXAMPLES["cooling_performance"]
    else:
        return _TRAINING_EXAMPLES["general"]


def _build_agent_instruction(fault_type: str, event: dict) -> str:
    """
    Agent computes sensor context flags and writes a focused instruction
    for this specific event. Replaces the static dynamic_agent_instruction.
    """
    sensors = event.get("raw_sensor_vital_signs", {})
    oat    = sensors.get("outside_air_temp_mean_F")
    sat    = sensors.get("supply_air_temp_mean_F")
    zone   = sensors.get("zone_temp_mean_F")
    s1_pct = sensors.get("stage_1_active_pct")
    s2_pct = sensors.get("stage_2_active_pct")

    flags = []

    # OAT — lockout check
    if oat is not None:
        if oat < 45:
            flags.append(f"OAT is {oat}°F — below the default 45°F cooling lockout threshold; cooling may be locked out")
        elif oat < 55:
            flags.append(f"OAT is {oat}°F — below 55°F; check whether cooling lockout behavior applies to this unit's configuration")
        else:
            flags.append(f"OAT is {oat}°F — above lockout thresholds; cooling lockout is not expected")

    # SAT — discharge check
    if sat is not None:
        if sat < 50:
            flags.append(f"SAT is {sat}°F — below the 50°F minimum allowed; flag as possible sensor or system issue")
        elif sat > 120:
            flags.append(f"SAT is {sat}°F — above the 120°F maximum allowed; flag as possible sensor or system issue")
        elif sat > 55:
            flags.append(f"SAT is {sat}°F — {sat - 55:.1f}°F above the 55°F discharge target")
        else:
            flags.append(f"SAT is {sat}°F — within the normal discharge range")

    # Zone temp — setpoint check
    if zone is not None:
        if zone > 75:
            flags.append(f"Zone temp is {zone}°F — above the 75°F occupied cooling setpoint; cooling demand likely exists")
        elif zone > 82:
            flags.append(f"Zone temp is {zone}°F — above even the 82°F unoccupied setpoint; high demand confirmed")
        else:
            flags.append(
                f"Zone temp is {zone}°F — below the 75°F occupied setpoint; "
                "active cooling demand cannot be confirmed; check occupancy and active setpoint in BMS"
            )

    # Staging
    if s1_pct is not None and s2_pct is not None:
        flags.append(f"Stage 1 active: {s1_pct}% | Stage 2 active: {s2_pct}%")
        if s1_pct > 50 and s2_pct == 0:
            flags.append("Stage 2 shows zero activity while Stage 1 is running — this pattern may be consistent with a possible staging issue")
    else:
        flags.append("Staging data not available in this event — state in the report that Stage 1 and Stage 2 status must be checked in BMS")

    # Fault-specific focus
    f = fault_type.lower()
    if any(k in f for k in ["stage", "staging"]):
        focus = (
            "Focus on whether Stage 2 engaged when needed. "
            "If Stage 2 is absent or low while zone temperature is above setpoint, "
            "describe this as a possible staging anomaly — do not confirm a staging fault."
        )
    elif any(k in f for k in ["cooling", "compressor"]):
        focus = (
            "Focus on whether supply air temperature met the 55°F discharge target with active compressor stages. "
            "Describe elevated SAT as a possible cooling performance issue — "
            "do not confirm a compressor or refrigerant fault."
        )
    elif any(k in f for k in ["fan", "airflow"]):
        focus = (
            "Focus on supply air temperature and zone temperature patterns that may suggest restricted airflow. "
            "Do not confirm a fan or airflow fault from sensor averages alone."
        )
    else:
        focus = (
            "Analyze the available sensor data for patterns that may indicate a suspected cooling anomaly. "
            "Do not confirm any specific fault cause."
        )

    flag_lines = "\n".join(f"  - {fl}" for fl in flags) if flags else "  - No pre-computed sensor flags available."

    return f"""AGENT-GENERATED FOCUS INSTRUCTION FOR THIS EVENT
Fault type flagged: {fault_type}

Focus: {focus}

Pre-computed sensor context flags (use these to guide the diagnosis section):
{flag_lines}
""".strip()


# ══════════════════════════════════════════════════════════════════
# SECTION 5 — UTILITY HELPERS
# ══════════════════════════════════════════════════════════════════

def _read_json(file_path: Path) -> list:
    return json.loads(file_path.read_text(encoding="utf-8"))


def _find_event(events: list, event_id: str) -> dict | None:
    for event in events:
        if event.get("event_id") == event_id:
            return event
    return None


# ══════════════════════════════════════════════════════════════════
# SECTION 6 — MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════

def build_prompt(unit_file_name: str, event_id: str, notes: str = "", memory_context: str = "") -> str:
    """
    Agent-driven prompt builder.
    Assembles a complete, standardized prompt for one RTU fault event.
    No external prompt file is required.

    Args:
        unit_file_name:  JSON filename, e.g. "O25_summary.json"
        event_id:        Event identifier, e.g. "EVT-106"
        notes:           Optional context string (cooling mode, run config, etc.)
        memory_context:  Optional memory string from load_memory() — past reports for this RTU

    Returns:
        A fully assembled prompt string ready to send to Claude via Bedrock.

    Raises:
        FileNotFoundError: if the JSON file does not exist
        ValueError:        if the event_id is not found in the file
    """
    json_path = Path(__file__).resolve().parents[2] / "S3_Staging/trigger_events" / unit_file_name

    if not json_path.exists():
        raise FileNotFoundError(f"Could not find JSON file: {json_path}")

    events = _read_json(json_path)
    event  = _find_event(events, event_id)

    if event is None:
        raise ValueError(f"Event ID '{event_id}' was not found in '{unit_file_name}'.")

    # Schema check
    schema_result = validate_event_schema(event)
    schema_notes  = format_schema_notes(schema_result)
    event_json    = json.dumps(event, indent=2)

    # Agent routing
    fault_type         = event.get("fault_type", "Unknown Fault")
    training_example   = _select_training_example(fault_type)
    agent_instruction  = _build_agent_instruction(fault_type, event)

    # Memory section — only included if memory exists
    memory_section = ""
    if memory_context:
        memory_section = f"""
{'━' * 60}
{memory_context}
"""

    # Final prompt assembly
    prompt = f"""\
{_SYSTEM_INSTRUCTIONS}

{'━' * 60}
{_OUTPUT_FORMAT}

{'━' * 60}
{training_example}

{'━' * 60}
{agent_instruction}
{memory_section}
{'━' * 60}
USER INPUT
Unit file  : {unit_file_name}
Event ID   : {event_id}
Notes      : {notes if notes else "No additional notes provided."}

SCHEMA CHECK NOTES:
{schema_notes}

EVENT DATA (read from JSON):
{event_json}

{'━' * 60}
Now generate the diagnostic report for the event above.
Follow the output format exactly. Use the training example as your tone and structure guide.
If agent memory is provided above, reference relevant past patterns in the DIAGNOSIS section.
"""

    return prompt.strip()