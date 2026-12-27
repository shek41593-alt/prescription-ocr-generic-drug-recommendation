"""
Phase 51 Partial Line & Contextual Line Association Engine
Identifies strength-only or incomplete medicine lines (e.g., "of 40mg") and associates them with neighboring lines.
Requires explicit contextual evidence before forming a complete query, otherwise triggers HUMAN_VERIFICATION_REQUIRED.
"""
import re
from typing import List, Dict, Any, Optional

STRENGTH_REGEX = r'\b(\d+(?:\.\d+)?)\s*(mg|g|mcg|ml|iu|%)\b'

class PartialLineHandler:
    def process_lines(self, lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not lines:
            return []

        processed_lines = []
        n_lines = len(lines)

        for idx, line in enumerate(lines):
            text = line.get("text", "").strip()
            if not text:
                continue

            # Strip strength & common dosage form tokens to check for substantive brand name words
            sub_text = re.sub(STRENGTH_REGEX, '', text, flags=re.IGNORECASE)
            words = [w.strip() for w in sub_text.split() if w.strip()]
            
            substantive_words = [
                w for w in words 
                if len(w) >= 3 
                and not w.isdigit() 
                and w.lower() not in ('of', 'tab', 'tablet', 'cap', 'capsule', 'mg', 'g', 'mcg', 'ml', 'iu', '%')
            ]
            
            has_substantive_name = len(substantive_words) >= 1
            has_strength = bool(re.search(STRENGTH_REGEX, text.lower()))

            if has_strength and not has_substantive_name:
                extracted_strength = re.search(STRENGTH_REGEX, text.lower()).group(0)
                associated_text = None
                associated_line_id = None

                # Search preceding line (line N-1) for partial brand/drug name
                if idx > 0:
                    prev_line = lines[idx - 1]
                    prev_txt = prev_line.get("text", "").strip()
                    if prev_txt and not re.search(STRENGTH_REGEX, prev_txt.lower()):
                        associated_text = f"{prev_txt} {extracted_strength}"
                        associated_line_id = prev_line.get("line_id")

                # Search following line (line N+1) if preceding line didn't match
                if not associated_text and idx < n_lines - 1:
                    next_line = lines[idx + 1]
                    next_txt = next_line.get("text", "").strip()
                    if next_txt and not re.search(STRENGTH_REGEX, next_txt.lower()):
                        associated_text = f"{next_txt} {extracted_strength}"
                        associated_line_id = next_line.get("line_id")

                if associated_text:
                    line["is_partial_line"] = True
                    line["associated_context"] = associated_text
                    line["associated_line_id"] = associated_line_id
                    line["query_text"] = associated_text
                    line["status"] = "CONTEXTUALLY_ASSOCIATED"
                else:
                    line["is_partial_line"] = True
                    line["associated_context"] = None
                    line["query_text"] = text
                    line["status"] = "UNASSOCIATED_PARTIAL_STRENGTH"
                    line["requires_human_review"] = True
            else:
                line["is_partial_line"] = False
                line["query_text"] = text
                line["status"] = "COMPLETE_LINE"

            processed_lines.append(line)

        return processed_lines
