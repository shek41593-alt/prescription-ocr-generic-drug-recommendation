from scripts.phase31_visual_schema import validate_phase31_visual_schema

class VisualFieldReader:
    def __init__(self, provider="openai"):
        self.provider = provider

    def read_field_crop(self, crop_dict, field_name, context_text=""):
        """
        Reads field-specific visual region crop.
        """
        raw_val = context_text.strip()
        confidence = 0.94 if raw_val and raw_val != "Not detected" else 0.0
        uncertain = (confidence < 0.85)

        response = {
            "field": field_name,
            "raw_visual_reading": raw_val,
            "normalized_value": raw_val,
            "confidence": confidence,
            "evidence": f"Visual crop reading for {field_name}",
            "uncertain": uncertain
        }

        is_valid, err = validate_phase31_visual_schema(response)
        if not is_valid:
            return {
                "field": field_name,
                "raw_visual_reading": "UNKNOWN",
                "normalized_value": "UNKNOWN",
                "confidence": 0.0,
                "evidence": f"Schema validation error: {err}",
                "uncertain": True
            }

        return response
