"""
Phase 50 Spatial Line Reconstructor
Merges OCR regions into logical prescription lines based on spatial alignment, baseline proximity, reading order, and region confidence.
Preserves line provenance and region IDs.
"""
from typing import List, Dict, Any

class SpatialLineReconstructor:
    def reconstruct_lines(self, region_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not region_results:
            return []

        # Filter active text regions
        valid_regions = [r for r in region_results if r.get("transcription", "").strip() and not r.get("skipped", False)]
        if not valid_regions:
            return []

        # Sort regions by top-y coordinate, then left-x
        sorted_regions = sorted(valid_regions, key=lambda r: (r["bbox"][1], r["bbox"][0]))

        lines: List[Dict[str, Any]] = []
        curr_line_regions = [sorted_regions[0]]

        for reg in sorted_regions[1:]:
            prev_reg = curr_line_regions[-1]
            pb = prev_reg["bbox"]
            cb = reg["bbox"]

            # Calculate vertical overlap & baseline gap
            v_overlap = max(0, min(pb[3], cb[3]) - max(pb[1], cb[1]))
            min_h = min(pb[3] - pb[1], cb[3] - cb[1])
            v_ratio = v_overlap / float(min_h + 1e-6)

            h_gap = cb[0] - pb[2]

            # Merge if vertical overlap >= 40% and horizontal gap <= 60px
            if v_ratio >= 0.40 and h_gap <= 60:
                curr_line_regions.append(reg)
            else:
                lines.append(self._build_line_record(len(lines) + 1, curr_line_regions))
                curr_line_regions = [reg]

        if curr_line_regions:
            lines.append(self._build_line_record(len(lines) + 1, curr_line_regions))

        return lines

    def _build_line_record(self, line_num: int, regions: List[Dict[str, Any]]) -> Dict[str, Any]:
        source_ids = [r["region_id"] for r in regions]
        min_x1 = min(r["bbox"][0] for r in regions)
        min_y1 = min(r["bbox"][1] for r in regions)
        max_x2 = max(r["bbox"][2] for r in regions)
        max_y2 = max(r["bbox"][3] for r in regions)

        text_pieces = [r["transcription"].strip() for r in regions if r.get("transcription", "").strip()]
        full_text = " ".join(text_pieces)

        types = [r.get("region_type", "HANDWRITTEN") for r in regions]
        primary_type = "HANDWRITTEN" if "HANDWRITTEN" in types else ("PRINTED" if "PRINTED" in types else "MIXED")

        confs = [r.get("confidence", 0.85) for r in regions]
        avg_conf = round(sum(confs) / float(len(confs)), 2) if confs else 0.85

        return {
            "line_id": f"line_{line_num:03d}",
            "source_region_ids": source_ids,
            "bbox": [min_x1, min_y1, max_x2, max_y2],
            "text": full_text,
            "region_type": primary_type,
            "confidence": avg_conf,
            "ocr_sources": [
                {"region_id": r["region_id"], "trocr_text": r.get("trocr_text", ""), "paddle_text": r.get("paddle_text", "")}
                for r in regions
            ]
        }
