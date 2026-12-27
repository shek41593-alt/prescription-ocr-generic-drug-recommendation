def validate_order_consistency(order_obj):
    """
    Checks internal coherence of a PrescriptionOrder object and flags metadata leakage.
    Returns status: CONFIRMED, REVIEW_REQUIRED, or LEAKAGE_SUSPECTED.
    """
    order_dict = order_obj.to_dict() if hasattr(order_obj, 'to_dict') else order_obj

    med = order_dict.get("medicine", "")
    freq = order_dict.get("frequency", "")
    route = order_dict.get("route", "")

    # 1. IV fluid rate attached to regular tablet/capsule
    if "ml/hr" in str(freq).lower() or "ml/hr" in str(route).lower():
        if not any(f in med.lower() for f in ["normal saline", "ringer", "dns", "d5", "ivf", "ns", "rl"]):
            return "LEAKAGE_SUSPECTED"

    # 2. Duplicate contradictory frequencies
    if "1-0-1" in str(freq) and "1-0-0" in str(freq):
        return "LEAKAGE_SUSPECTED"

    return "CONFIRMED"
