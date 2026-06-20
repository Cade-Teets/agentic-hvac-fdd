# Basic schema checks for each fault/anomaly event.
# This does not stop the report unless a major field is missing.
# It helps document missing data before sending the event to Claude.


REQUIRED_TOP_LEVEL_FIELDS = [
    "event_id",
    "rtu_id",
    "temporal_boundaries",
    "raw_sensor_vital_signs",
    "catboost_model_reasoning",
]


REQUIRED_TIME_FIELDS = [
    "start_time",
    "end_time",
    "total_duration_hours",
]


REQUIRED_SENSOR_FIELDS = [
    "outside_air_temp_mean_F",
    "supply_air_temp_mean_F",
    "zone_temp_mean_F",
]


OPTIONAL_BUT_USEFUL_SENSOR_FIELDS = [
    "supply_air_temp_min_F",
    "supply_air_temp_max_F",
    "zone_temp_max_F",
    "outside_humidity_mean_pct",
    "stage_1_activated",
    "stage_1_active_hours",
    "stage_1_active_pct",
    "stage_2_activated",
    "stage_2_active_hours",
    "stage_2_active_pct",
    "stage_pattern",
]


def validate_event_schema(event):
    missing_required = []
    missing_optional = []

    for field in REQUIRED_TOP_LEVEL_FIELDS:
        if field not in event:
            missing_required.append(field)

    temporal = event.get("temporal_boundaries", {})
    for field in REQUIRED_TIME_FIELDS:
        if field not in temporal:
            missing_required.append(f"temporal_boundaries.{field}")

    sensors = event.get("raw_sensor_vital_signs", {})
    for field in REQUIRED_SENSOR_FIELDS:
        if field not in sensors:
            missing_required.append(f"raw_sensor_vital_signs.{field}")

    for field in OPTIONAL_BUT_USEFUL_SENSOR_FIELDS:
        if field not in sensors:
            missing_optional.append(f"raw_sensor_vital_signs.{field}")

    reasoning = event.get("catboost_model_reasoning", {})
    if "top_prediction_drivers" not in reasoning:
        missing_required.append("catboost_model_reasoning.top_prediction_drivers")

    return {
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "is_valid": len(missing_required) == 0,
    }


def format_schema_notes(schema_result):
    notes = []

    if schema_result["missing_required"]:
        notes.append(
            "Missing required fields: "
            + ", ".join(schema_result["missing_required"])
        )

    if schema_result["missing_optional"]:
        notes.append(
            "Missing optional/useful fields: "
            + ", ".join(schema_result["missing_optional"])
        )

    if not notes:
        return "Schema check passed. No required fields are missing."

    return "\n".join(notes)