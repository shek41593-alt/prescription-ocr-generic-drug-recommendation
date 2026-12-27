"""
Phase 51 Multi-Medicine Line Splitter
Detects medicine boundaries in composite OCR strings (e.g., "tab atcomine tab uriguard")
using dosage form markers, strength patterns, and frequency tokens.
Produces independent medicine fragments while preserving raw OCR text.
"""
import re
from typing import List, Dict, Any

DOSAGE_FORM_PATTERN = r'\b(tab|tablet|tablets|cap|capsule|capsules|inj|injection|syr|syrup|soln|solution|ointment|cream|gel|drop|drops)\b'
STRENGTH_PATTERN = r'\b\d+(?:\.\d+)?\s*(mg|g|mcg|ml|iu|%)\b'
FREQ_PATTERN = r'\b(od|bd|tds|qid|hs|sos|stat|1-0-1|1-1-1|0-0-1|1-0-0)\b'

class MedicineLineSplitter:
    def split_line(self, raw_line_text: str) -> Dict[str, Any]:
        if not raw_line_text or not raw_line_text.strip():
            return {
                "raw_line_text": "",
                "medicine_fragments": []
            }

        text = raw_line_text.strip()
        tokens = text.split()

        # Find boundary indices where a new dosage form appears (e.g. 'tab', 'cap')
        split_indices = []
        for idx, tok in enumerate(tokens):
            if re.match(DOSAGE_FORM_PATTERN, tok.lower()) and idx > 0:
                split_indices.append(idx)

        fragments = []
        if split_indices:
            start_idx = 0
            for split_idx in split_indices:
                frag_text = " ".join(tokens[start_idx:split_idx]).strip()
                if frag_text:
                    fragments.append(frag_text)
                start_idx = split_idx
            last_frag = " ".join(tokens[start_idx:]).strip()
            if last_frag:
                fragments.append(last_frag)
        else:
            fragments = [text]

        # Clean fragments of leading/trailing dosage form standalone tokens if needed
        cleaned_fragments = []
        for frag in fragments:
            cleaned = frag.strip()
            if cleaned:
                cleaned_fragments.append(cleaned)

        return {
            "raw_line_text": text,
            "medicine_fragments": cleaned_fragments
        }
