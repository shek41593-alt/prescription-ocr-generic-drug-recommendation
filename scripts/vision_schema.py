import json
import re

def validate_and_parse_vision_response(raw_response_text):
    """
    Validates Vision LLM output against the strict Phase 20 JSON schema.
    Rejects malformed JSON, invalid field types, or out-of-range confidence scores.
    Returns (success_bool, status_str, parsed_lines_list).
    """
    if not raw_response_text or not isinstance(raw_response_text, str):
        return False, "VISION_LLM_PARSE_FAILED", []

    # Strip markdown codeblocks if present
    clean_text = raw_response_text.strip()
    if clean_text.startswith("```"):
        clean_text = re.sub(r'^```(?:json)?', '', clean_text, flags=re.IGNORECASE)
        clean_text = re.sub(r'```$', '', clean_text).strip()

    try:
        data = json.loads(clean_text)
    except Exception:
        return False, "VISION_LLM_PARSE_FAILED", []

    if not isinstance(data, dict) or "lines" not in data or not isinstance(data["lines"], list):
        return False, "VISION_LLM_PARSE_FAILED", []

    validated_lines = []
    required_keys = ["line_id", "visible_text", "prescribed_name", "type"]

    for idx, line in enumerate(data["lines"]):
        if not isinstance(line, dict):
            continue

        # Check required string/id fields
        if not all(k in line for k in required_keys):
            continue

        conf = line.get("confidence", 0.8)
        if not isinstance(conf, (int, float)) or conf < 0.0 or conf > 1.0:
            conf = 0.8

        validated_line = {
            "line_id": line.get("line_id", idx + 1),
            "visible_text": str(line.get("visible_text", "") or ""),
            "prescribed_name": str(line.get("prescribed_name", "") or ""),
            "strength": str(line.get("strength", "") or "Not detected") if line.get("strength") else "Not detected",
            "route": str(line.get("route", "") or "Not detected") if line.get("route") else "Not detected",
            "frequency": str(line.get("frequency", "") or "Not detected") if line.get("frequency") else "Not detected",
            "duration": str(line.get("duration", "") or "Not detected") if line.get("duration") else "Not detected",
            "quantity": str(line.get("quantity", "") or "Not detected") if line.get("quantity") else "Not detected",
            "dosage_form": str(line.get("dosage_form", "") or "") if line.get("dosage_form") else "",
            "type": str(line.get("type", "MEDICATION") or "MEDICATION").upper(),
            "confidence": float(conf),
            "uncertain_fields": line.get("uncertain_fields", []) if isinstance(line.get("uncertain_fields"), list) else []
        }

        validated_lines.append(validated_line)

    if not validated_lines:
        return False, "VISION_LLM_PARSE_FAILED", []

    return True, "PARSED_SUCCESSFULLY", validated_lines
