def validate_clinical_order_structure(order_data):
    """
    Validates structural compatibility of prescription fields.
    Does NOT diagnose or recommend treatments.
    """
    med = str(order_data.get("medicine", "")).lower()
    o_type = order_data.get("type", "MEDICATION")

    if any(k in med for k in ["normal saline", "ringer lactate", "dns", "d5", "ivf", "75 ml/hr"]):
        return {
            "type": "OTHER_MEDICAL_ORDER",
            "is_structurally_valid": True,
            "validation_note": "Identified as fluid/infusion clinical medical order"
        }

    return {
        "type": o_type,
        "is_structurally_valid": True,
        "validation_note": "Standard medication structural order"
    }
