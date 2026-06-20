"""
evaluate_report.py — Structured Output Validation
===================================================
Upgraded from keyword checking to structured JSON validation.

What changed:
  - Claude now returns JSON instead of free text
  - Each field is validated programmatically before the report is assembled
  - Word limits are enforced per field
  - Missing fields are caught immediately
  - Forbidden terms are checked per field
  - The final report is assembled from validated JSON — not saved as free text

Two-stage validation:
  Stage 1 — validate_json_structure(): checks the JSON is parseable and complete
  Stage 2 — evaluate_report(): checks content rules (forbidden terms, disclaimer, word limits)
"""

import json


# ══════════════════════════════════════════════════════════════════
# VALIDATION RULES
# ══════════════════════════════════════════════════════════════════

REQUIRED_FIELDS = [
    "detection",
    "diagnosis",
    "recommended_action",
    "missing_data",
    "disclaimer",
]

WORD_LIMITS = {
    "detection":          40,
    "diagnosis":          150,
    "recommended_action": 110,
}

FORBIDDEN_TERMS = [
    "confirmed compressor failure",
    "confirmed refrigerant issue",
    "confirmed refrigerant undercharge",
    "confirmed refrigerant overcharge",
    "confirmed staging failure",
    "confirmed staging fault",
    "confirmed economizer fault",
    "confirmed sensor fault",
    "CatBoost",
    "predict_proba",
    "machine learning",
    "model confidence",
    "anomaly score",
]

REQUIRED_DISCLAIMER = (
    "This report is for diagnostic support only. All findings must be "
    "verified on site by a qualified technician before any action is taken."
)


# ══════════════════════════════════════════════════════════════════
# STAGE 1 — JSON STRUCTURE VALIDATION
# ══════════════════════════════════════════════════════════════════

def validate_json_structure(raw_response: str) -> dict:
    """
    Attempts to parse Claude's response as JSON and checks all required fields exist.

    Returns:
        {
            "valid": bool,
            "parsed": dict or None,
            "errors": list of error strings
        }
    """
    errors = []

    # Strip markdown code fences if Claude wrapped the JSON
    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(
            line for line in lines
            if not line.strip().startswith("```")
        ).strip()

    # Attempt JSON parse
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as e:
        return {
            "valid": False,
            "parsed": None,
            "errors": [f"Response is not valid JSON: {str(e)}"]
        }

    # Check all required fields exist and are non-empty
    for field in REQUIRED_FIELDS:
        if field not in parsed:
            errors.append(f"Missing required field: '{field}'")
        elif not parsed[field]:
            errors.append(f"Field '{field}' is empty")

    # Check recommended_action is a list
    if "recommended_action" in parsed and not isinstance(parsed["recommended_action"], list):
        errors.append("'recommended_action' must be a list of strings")

    return {
        "valid": len(errors) == 0,
        "parsed": parsed if len(errors) == 0 else None,
        "errors": errors
    }


# ══════════════════════════════════════════════════════════════════
# STAGE 2 — CONTENT VALIDATION
# ══════════════════════════════════════════════════════════════════

def evaluate_report(parsed: dict) -> dict:
    """
    Validates content rules on the parsed JSON fields.
    Called after validate_json_structure() confirms the JSON is valid.

    Args:
        parsed: The parsed JSON dict from validate_json_structure()

    Returns:
        Evaluation results dict compatible with existing pipeline.
    """
    forbidden_terms_found = []
    word_limit_violations = []
    missing_sections      = []

    # Check forbidden terms across all text fields
    text_fields = {
        "detection":  parsed.get("detection", ""),
        "diagnosis":  parsed.get("diagnosis", ""),
        "recommended_action": " ".join(parsed.get("recommended_action", [])),
    }

    for field_name, text in text_fields.items():
        text_lower = text.lower()
        for term in FORBIDDEN_TERMS:
            if term.lower() in text_lower:
                forbidden_terms_found.append(f"{term} (in {field_name})")

    # Check word limits per field
    for field, limit in WORD_LIMITS.items():
        if field == "recommended_action":
            text = " ".join(parsed.get(field, []))
        else:
            text = parsed.get(field, "")

        word_count = len(text.split())
        if word_count > limit:
            word_limit_violations.append(
                f"'{field}' is {word_count} words — limit is {limit}"
            )

    # Check required fields are present
    for field in REQUIRED_FIELDS:
        if field not in parsed or not parsed[field]:
            missing_sections.append(field)

    # Check disclaimer
    has_disclaimer = REQUIRED_DISCLAIMER in parsed.get("disclaimer", "")

    passed = (
        len(missing_sections) == 0
        and len(forbidden_terms_found) == 0
        and len(word_limit_violations) == 0
        and has_disclaimer
    )

    return {
        "passed":               passed,
        "missing_sections":     missing_sections,
        "forbidden_terms_found": forbidden_terms_found,
        "word_limit_violations": word_limit_violations,
        "has_disclaimer":       has_disclaimer,
    }


# ══════════════════════════════════════════════════════════════════
# REPORT ASSEMBLER — builds final markdown from validated JSON
# ══════════════════════════════════════════════════════════════════

def assemble_report(parsed: dict, unit_id: str = "", event_id: str = "",
                    period: str = "", duration: str = "", fault: str = "") -> str:
    """
    Assembles the final markdown report from validated JSON fields.
    This is the only place free text is written — after validation passes.
    """
    action_lines = "\n".join(
        f"{i+1}. {item}"
        for i, item in enumerate(parsed.get("recommended_action", []))
    )

    missing = parsed.get("missing_data", "None")
    if isinstance(missing, list):
        missing = ", ".join(missing) if missing else "None"

    return f"""# Carrier 48HC RTU — Cooling Fault Diagnostic Report

| Field    | Value                    |
|----------|--------------------------|
| Unit     | {unit_id}                |
| Event    | {event_id}               |
| Period   | {period}                 |
| Duration | {duration}               |
| Fault    | {fault}                  |

---

## DETECTION
{parsed.get("detection", "")}

---

## DIAGNOSIS
{parsed.get("diagnosis", "")}

⚠ Missing data: {missing}

---

## RECOMMENDED ACTION
{action_lines}

---

*{parsed.get("disclaimer", REQUIRED_DISCLAIMER)}*"""


# ══════════════════════════════════════════════════════════════════
# FORMAT EVALUATION RESULTS — unchanged interface for demo_agent.py
# ══════════════════════════════════════════════════════════════════

def format_evaluation_results(results: dict) -> str:
    lines = ["Evaluation Results"]
    lines.append(f"Passed: {results['passed']}")

    if results.get("missing_sections"):
        lines.append("Missing sections: " + ", ".join(results["missing_sections"]))
    else:
        lines.append("Missing sections: None")

    if results.get("forbidden_terms_found"):
        lines.append("Forbidden terms found: " + ", ".join(results["forbidden_terms_found"]))
    else:
        lines.append("Forbidden terms found: None")

    if results.get("word_limit_violations"):
        lines.append("Word limit violations: " + ", ".join(results["word_limit_violations"]))
    else:
        lines.append("Word limit violations: None")

    lines.append(f"Disclaimer present: {results['has_disclaimer']}")

    return "\n".join(lines)