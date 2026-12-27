import difflib

class ModelFusionEngine:
    def __init__(self):
        pass

    def fuse(self, ocr_results):
        all_candidates = []
        model_statuses = {}

        for res in ocr_results:
            src_model = res.get("model", "unknown")
            status = res.get("status", "BLOCKED")
            model_statuses[src_model] = status
            
            cands = res.get("candidates", [])
            for c in cands:
                all_candidates.append(c)

        if not all_candidates:
            return {
                "fused_text": None,
                "confidence": None,
                "provenance": "UNKNOWN",
                "all_candidates": [],
                "fusion_status": "NO_CANDIDATES_PRODUCED"
            }

        # Deduplicate & group spatial/text similarity candidates
        unique_texts = {}
        for c in all_candidates:
            txt = c.get("normalized_text", "").strip()
            if not txt: continue
            if txt not in unique_texts:
                unique_texts[txt] = {
                    "text": c.get("text"),
                    "normalized_text": txt,
                    "models": [c.get("source_model")],
                    "confidences": [c.get("confidence")] if c.get("confidence") is not None else [],
                    "bbox": c.get("bbox")
                }
            else:
                unique_texts[txt]["models"].append(c.get("source_model"))
                if c.get("confidence") is not None:
                    unique_texts[txt]["confidences"].append(c.get("confidence"))

        fused_candidates = []
        for txt, meta in unique_texts.items():
            avg_conf = sum(meta["confidences"]) / len(meta["confidences"]) if meta["confidences"] else None
            fused_candidates.append({
                "text": meta["text"],
                "normalized_text": txt,
                "confidence": avg_conf,
                "models_agreeing": meta["models"],
                "bbox": meta["bbox"],
                "provenance": "EXPLICIT" if len(meta["models"]) > 1 else "SINGLE_MODEL"
            })

        # Primary selection candidate (for downstream medicine database lookup)
        best_cand = fused_candidates[0] if fused_candidates else None

        return {
            "primary_candidate": best_cand["text"] if best_cand else None,
            "primary_normalized": best_cand["normalized_text"] if best_cand else None,
            "confidence": best_cand["confidence"] if best_cand else None,
            "provenance": best_cand["provenance"] if best_cand else "UNKNOWN",
            "fused_candidates": fused_candidates,
            "model_statuses": model_statuses,
            "fusion_status": "SUCCESS"
        }
