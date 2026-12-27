from datetime import datetime

class ReviewCase:
    def __init__(self, record_id, order_id, region_id, raw_ocr, predicted_values, field_confidences, failure_category, review_required=True, candidate_values=None):
        self.record_id = record_id
        self.order_id = order_id
        self.region_id = region_id
        self.raw_ocr = raw_ocr
        self.predicted_values = predicted_values
        self.field_confidences = field_confidences
        self.failure_category = failure_category
        self.review_required = review_required
        self.candidate_values = candidate_values or {}

    def to_dict(self):
        return {
            "record_id": self.record_id,
            "order_id": self.order_id,
            "region_id": self.region_id,
            "raw_ocr": self.raw_ocr,
            "predicted_values": self.predicted_values,
            "field_confidences": self.field_confidences,
            "failure_category": self.failure_category,
            "review_required": self.review_required,
            "candidate_values": self.candidate_values
        }

class CorrectionRecord:
    def __init__(self, record_id, order_id, region_id, field, original_value, corrected_value, original_confidence, reviewer_decision, correction_reason, provenance="HUMAN_CONFIRMED"):
        self.correction_id = f"corr_{record_id}_{field}"
        self.record_id = record_id
        self.order_id = order_id
        self.region_id = region_id
        self.field = field
        self.original_value = original_value
        self.corrected_value = corrected_value
        self.original_confidence = original_confidence
        self.reviewer_decision = reviewer_decision
        self.correction_reason = correction_reason
        self.provenance = provenance
        self.timestamp = datetime.now().isoformat()

    def to_dict(self):
        return {
            "correction_id": self.correction_id,
            "record_id": self.record_id,
            "order_id": self.order_id,
            "region_id": self.region_id,
            "field": self.field,
            "original_value": self.original_value,
            "corrected_value": self.corrected_value,
            "original_confidence": self.original_confidence,
            "reviewer_decision": self.reviewer_decision,
            "correction_reason": self.correction_reason,
            "provenance": self.provenance,
            "timestamp": self.timestamp
        }
