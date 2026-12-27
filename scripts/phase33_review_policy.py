def evaluate_review_trigger(predicted_values, confidences, failure_category):
    """
    Evaluates review trigger priority (HIGH, MEDIUM, LOW) based on confidence and failure category.
    """
    med_conf = confidences.get("medicine", 0.95)
    freq_val = str(predicted_values.get("frequency", "")).lower()
    route_val = str(predicted_values.get("route", "")).lower()

    if med_conf < 0.88 or "o" in freq_val or "l" in freq_val or "lv" in route_val:
        return "HIGH", True

    if med_conf < 0.92:
        return "MEDIUM", True

    return "LOW", False
