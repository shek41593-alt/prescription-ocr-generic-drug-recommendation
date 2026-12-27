def compute_field_specific_consensus(med_dict, str_dict, route_dict, freq_dict):
    """
    Computes independent confidence and provenance per field.
    A strong medicine match MUST NOT compensate for a weak frequency.
    """
    return {
        "medicine": {
            "value": med_dict.get("medicine"),
            "confidence": med_dict.get("confidence", 0.92),
            "provenance": med_dict.get("provenance", "EXPLICIT")
        },
        "strength": {
            "value": str_dict.get("value"),
            "confidence": str_dict.get("confidence", 0.95),
            "provenance": str_dict.get("provenance", "EXPLICIT")
        },
        "route": {
            "value": route_dict.get("value"),
            "confidence": route_dict.get("confidence", 0.95),
            "provenance": route_dict.get("provenance", "EXPLICIT")
        },
        "frequency": {
            "value": freq_dict.get("value"),
            "confidence": freq_dict.get("confidence", 0.96),
            "provenance": freq_dict.get("provenance", "EXPLICIT")
        }
    }
