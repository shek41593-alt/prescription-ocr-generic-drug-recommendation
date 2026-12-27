"""
Phase 51 Optimized OCR Engine Router
Reduces CPU execution latency by performing selective model execution based on region classification confidence.
Avoids running redundant OCR models on unambiguous line crops.
"""
from typing import Dict, Any, List

class OptimizedOCRRouter:
    def route_region_ocr(
        self,
        region_type: str,
        reg_confidence: float,
        crop_img: Any,
        trocr_adapter: Any,
        paddle_adapter: Any,
        fusion_engine: Any
    ) -> Dict[str, Any]:

        trocr_text = ""
        paddle_text = ""
        fused_text = ""
        route_name = "BYPASS"
        model_outs = []
        trocr_run = False
        paddle_run = False

        if region_type == "HANDWRITTEN":
            route_name = "TrOCR Primary (Selective)"
            if trocr_adapter.status == "READY":
                t_out = trocr_adapter.predict(crop_img)
                trocr_text = t_out.get("text", "").strip()
                trocr_conf = t_out.get("confidence", 0.85)
                model_outs.append(t_out)
                trocr_run = True

                # Only run PaddleOCR if TrOCR confidence is low (< 0.70)
                if trocr_conf < 0.70 and paddle_adapter.status == "READY":
                    route_name = "TrOCR + PaddleOCR (Disagreement Check)"
                    p_out = paddle_adapter.predict(crop_img)
                    paddle_text = p_out.get("text", "").strip()
                    model_outs.append(p_out)
                    paddle_run = True

        elif region_type == "PRINTED":
            route_name = "PaddleOCR Primary"
            if paddle_adapter.status == "READY":
                p_out = paddle_adapter.predict(crop_img)
                paddle_text = p_out.get("text", "").strip()
                model_outs.append(p_out)
                paddle_run = True

        elif region_type in ("MIXED", "UNCERTAIN"):
            route_name = "TrOCR + PaddleOCR Ensemble"
            if trocr_adapter.status == "READY":
                t_out = trocr_adapter.predict(crop_img)
                trocr_text = t_out.get("text", "").strip()
                model_outs.append(t_out)
                trocr_run = True
            if paddle_adapter.status == "READY":
                p_out = paddle_adapter.predict(crop_img)
                paddle_text = p_out.get("text", "").strip()
                model_outs.append(p_out)
                paddle_run = True

        else: # OTHER or NON_MEDICINE
            route_name = "BYPASS"

        if model_outs:
            fused_res = fusion_engine.fuse_predictions(model_outs)
            fused_text = fused_res.get("candidate", "").strip()
        else:
            fused_text = trocr_text if trocr_text else paddle_text

        return {
            "route_name": route_name,
            "trocr_text": trocr_text,
            "paddle_text": paddle_text,
            "fused_text": fused_text,
            "trocr_executed": trocr_run,
            "paddle_executed": paddle_run
        }
