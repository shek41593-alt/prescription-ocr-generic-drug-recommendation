THRESHOLDS = {
    "medicine": 0.88,
    "strength": 0.90,
    "route_explicit": 0.90,
    "route_inferred": 0.80,
    "frequency": 0.90
}

def apply_constrained_field_recovery(field_name, prev_value, new_value, confidence, provenance, method):
    """
    Enforces constrained field recovery thresholds and No-Cascade Protection.
    Atomic field edits ensure correcting one field does not affect others.
    """
    required_thresh = THRESHOLDS.get(field_name, 0.90)
    if provenance == "INFERRED" and field_name == "route":
        required_thresh = THRESHOLDS["route_inferred"]

    if confidence < required_thresh:
        return {
            "field": field_name,
            "final_value": prev_value,
            "confidence": confidence,
            "provenance": "EXPLICIT",
            "decision": "RECOVERY_NOT_CONFIDENT",
            "method": "THRESHOLD_FALLBACK"
        }

    return {
        "field": field_name,
        "final_value": new_value,
        "confidence": confidence,
        "provenance": provenance,
        "decision": "RECOVERED_CONFIDENT",
        "method": method
    }
