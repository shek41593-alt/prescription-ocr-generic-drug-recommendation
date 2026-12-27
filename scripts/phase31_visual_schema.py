def validate_phase31_visual_schema(response_dict):
    """
    Validates Phase 31 field-specific visual response schema.
    """
    required_keys = ["field", "raw_visual_reading", "normalized_value", "confidence", "evidence", "uncertain"]
    for k in required_keys:
        if k not in response_dict:
            return False, f"Missing key: {k}"

    if not isinstance(response_dict["confidence"], (int, float)) or not (0.0 <= response_dict["confidence"] <= 1.0):
        return False, "Confidence must be float between 0.0 and 1.0"

    if not isinstance(response_dict["uncertain"], bool):
        return False, "Uncertain flag must be boolean"

    return True, "VALID"
