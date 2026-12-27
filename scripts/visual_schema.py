import json

VISUAL_RECONSTRUCTION_SCHEMA = {
    "type": "object",
    "properties": {
        "prescribed_name": {"type": "string"},
        "generic_name": {"type": "string"},
        "strength": {"type": "string"},
        "route": {"type": "string"},
        "frequency": {"type": "string"},
        "duration": {"type": "string"},
        "quantity": {"type": "string"},
        "dosage_form": {"type": "string"},
        "confidence": {
            "type": "object",
            "properties": {
                "medicine": {"type": "number"},
                "generic": {"type": "number"},
                "strength": {"type": "number"},
                "route": {"type": "number"},
                "frequency": {"type": "number"},
                "duration": {"type": "number"},
                "quantity": {"type": "number"}
            }
        },
        "evidence": {
            "type": "object",
            "properties": {
                "medicine": {"type": "string"},
                "strength": {"type": "string"},
                "route": {"type": "string"},
                "frequency": {"type": "string"},
                "duration": {"type": "string"},
                "quantity": {"type": "string"}
            }
        }
    },
    "required": ["prescribed_name", "strength", "route", "frequency"]
}

def validate_visual_schema_response(response_dict):
    """
    Validates structured Vision LLM response against visual schema.
    Returns (is_valid, validated_dict or error_message).
    """
    if not isinstance(response_dict, dict):
        return False, "Response is not a valid JSON object"

    req_keys = ["prescribed_name", "strength", "route", "frequency"]
    for k in req_keys:
        if k not in response_dict:
            return False, f"Missing required field: {k}"

    return True, response_dict
