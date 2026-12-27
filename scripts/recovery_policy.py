class RecoveryPolicy:
    @staticmethod
    def evaluate_field_recovery(field_name, original_val, recovered_val, method, confidence_before=0.80):
        """
        Evaluates recovery status and enforces No-Cascade Error Policy.
        Field recovery must NOT automatically overwrite unrelated fields.
        """
        if original_val == recovered_val or not recovered_val:
            return {
                "field": field_name,
                "status": "UNCHANGED_CONFIDENT",
                "final_value": original_val,
                "confidence": confidence_before,
                "reason": "Original value maintained",
                "inference_flag": False
            }

        return {
            "field": field_name,
            "status": "RECOVERED_LOCAL" if "RESOLVER" in method else "RECOVERED_MULTICROP",
            "original_value": original_val,
            "final_value": recovered_val,
            "confidence": min(0.98, confidence_before + 0.08),
            "reason": f"Recovered via {method}",
            "method": method,
            "inference_flag": "INFERENCE" in method
        }
