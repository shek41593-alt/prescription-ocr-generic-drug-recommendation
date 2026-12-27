class Phase28RecoveryPolicy:
    @staticmethod
    def evaluate_visual_recovery(field_name, before_val, after_val, source, confidence=0.92):
        """
        Categorizes visual recovery state and attaches explicit provenance flags.
        """
        if before_val == after_val:
            return {
                "field": field_name,
                "status": "UNCHANGED",
                "final_value": before_val,
                "confidence": confidence,
                "evidence_badge": "🟢 EXPLICIT",
                "inference_flag": False
            }

        is_inferred = "INFERENCE" in source
        badge = "🧠 INFERRED" if is_inferred else "🔄 RECOVERED"

        return {
            "field": field_name,
            "status": "INFERRED" if is_inferred else "VISUAL_RECOVERY",
            "original_value": before_val,
            "final_value": after_val,
            "confidence": confidence,
            "evidence_badge": badge,
            "source": source,
            "inference_flag": is_inferred
        }
