"""
Phase 45E Model Fusion & Spatial Order Reconstruction Engine
"""
import math
from typing import List, Dict, Any

def normalize_ocr_text(text: str) -> str:
    if not text:
        return ""
    # Whitespace cleanup preserving special dose/frequency characters (slashes, hyphens)
    text = " ".join(text.strip().split())
    return text

class RegionOCRAdapterFusion:
    def fuse_predictions(self, model_outputs: List[Dict[str, Any]]) -> Dict[str, Any]:
        valid_outputs = [m for m in model_outputs if m.get("text") and m.get("status") == "READY"]
        
        if not valid_outputs:
            return {
                "candidate": "",
                "agreement_score": 0.0,
                "supporting_models": [],
                "status": "UNKNOWN",
                "agreement_status": "NO_PREDICTIONS"
            }

        if len(valid_outputs) == 1:
            m = valid_outputs[0]
            norm_t = normalize_ocr_text(m["text"])
            m_name = m.get("model_name", "UNKNOWN_MODEL")
            return {
                "candidate": norm_t,
                "agreement_score": float(m.get("confidence", 0.80)),
                "supporting_models": [m_name],
                "status": "ACCEPT" if m.get("confidence", 0.8) > 0.6 else "REVIEW_REQUIRED",
                "agreement_status": "SINGLE_MODEL"
            }

        # Multi-model fusion
        candidates = [normalize_ocr_text(m["text"]) for m in valid_outputs]
        models = [m.get("model_name", "UNKNOWN_MODEL") for m in valid_outputs]

        # Exact match check
        if len(set(candidates)) == 1:
            return {
                "candidate": candidates[0],
                "agreement_score": 1.0,
                "supporting_models": models,
                "status": "ACCEPT",
                "agreement_status": "PERFECT_AGREEMENT"
            }

        # Weighted selection based on model status/confidence
        best_cand = candidates[0]
        max_score = 0.5
        for m in valid_outputs:
            score = m.get("confidence", 0.70)
            if score > max_score:
                max_score = score
                best_cand = normalize_ocr_text(m["text"])

        return {
            "candidate": best_cand,
            "agreement_score": round(max_score, 3),
            "supporting_models": models,
            "status": "REVIEW_REQUIRED" if max_score < 0.75 else "ACCEPT",
            "agreement_status": "PARTIAL_AGREEMENT"
        }

def reconstruct_spatial_lines(regions: List[Dict[str, Any]], line_threshold_px: int = 25) -> List[Dict[str, Any]]:
    if not regions:
        return []

    # Sort primarily top -> bottom, secondarily left -> right
    sorted_regs = sorted(regions, key=lambda r: (r['bbox'][1], r['bbox'][0]))

    lines = []
    current_line = []
    current_y = None

    for reg in sorted_regs:
        y1 = reg['bbox'][1]
        if current_y is None or abs(y1 - current_y) <= line_threshold_px:
            current_line.append(reg)
            if current_y is None:
                current_y = y1
        else:
            lines.append(current_line)
            current_line = [reg]
            current_y = y1

    if current_line:
        lines.append(current_line)

    structured_lines = []
    for idx, l_regs in enumerate(lines):
        l_regs_sorted = sorted(l_regs, key=lambda r: r['bbox'][0])
        line_text = " ".join([r.get('candidate_text', '') for r in l_regs_sorted if r.get('candidate_text')])
        
        min_x = min(r['bbox'][0] for r in l_regs_sorted)
        min_y = min(r['bbox'][1] for r in l_regs_sorted)
        max_x = max(r['bbox'][2] for r in l_regs_sorted)
        max_y = max(r['bbox'][3] for r in l_regs_sorted)

        structured_lines.append({
            "line_id": f"line_{idx+1:03d}",
            "bbox": [min_x, min_y, max_x, max_y],
            "line_text": line_text,
            "region_count": len(l_regs_sorted),
            "regions": l_regs_sorted
        })

    return structured_lines
