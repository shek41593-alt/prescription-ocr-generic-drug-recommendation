from scripts.phase33_human_review import CorrectionRecord

VALID_ROUTES = {"IV", "IM", "SC", "PO", "ORAL", "TOPICAL", "SL", "INHALATION"}

def review_route_field(case_obj, reviewer_input=None, decision="ACCEPT_CURRENT"):
    """
    Field-specific route human review.
    Returns CorrectionRecord object.
    """
    orig_val = case_obj.predicted_values.get("route", "Not detected")
    orig_conf = case_obj.field_confidences.get("route", 0.95)

    if decision == "CORRECT" and reviewer_input and reviewer_input.upper() in VALID_ROUTES:
        return CorrectionRecord(
            record_id=case_obj.record_id,
            order_id=case_obj.order_id,
            region_id=case_obj.region_id,
            field="route",
            original_value=orig_val,
            corrected_value=reviewer_input.upper(),
            original_confidence=orig_conf,
            reviewer_decision="CORRECTED",
            correction_reason="Reviewer verified explicit route handwriting",
            provenance="HUMAN_CONFIRMED"
        )

    return CorrectionRecord(
        record_id=case_obj.record_id,
        order_id=case_obj.order_id,
        region_id=case_obj.region_id,
        field="route",
        original_value=orig_val,
        corrected_value=orig_val,
        original_confidence=orig_conf,
        reviewer_decision="ACCEPTED",
        correction_reason="Confirmed current route prediction",
        provenance="HUMAN_CONFIRMED"
    )
