class MedicineSafetyGate:
    def __init__(self, confidence_threshold=0.85):
        self.confidence_threshold = confidence_threshold

    def evaluate(self, retrieval_result):
        if not retrieval_result:
            return {
                "passed": False,
                "status": "UNKNOWN",
                "action": "HUMAN_REVIEW_REQUIRED",
                "reason": "Null retrieval result"
            }

        status = retrieval_result.get("validation_status")
        conf = retrieval_result.get("confidence")

        # Zero Tolerance for false medicine identification
        if status == "MATCHED_WITH_CONFIDENCE" and conf is not None and conf >= self.confidence_threshold:
            return {
                "passed": True,
                "status": "CONFIRMED",
                "action": "DISPENSE_READY",
                "reason": f"High confidence match ({conf} >= {self.confidence_threshold})"
            }
        elif status == "HUMAN_REVIEW_REQUIRED" or (conf is not None and conf < self.confidence_threshold):
            return {
                "passed": False,
                "status": "HUMAN_REVIEW_REQUIRED",
                "action": "FLAG_FOR_PHARMACIST",
                "reason": f"Low confidence match ({conf} < {self.confidence_threshold}). Requires manual human review."
            }
        else:
            return {
                "passed": False,
                "status": "UNKNOWN",
                "action": "FLAG_FOR_PHARMACIST",
                "reason": "Unrecognized or unvalidated medicine candidate. Safety gate enforce zero false medicine identification."
            }
