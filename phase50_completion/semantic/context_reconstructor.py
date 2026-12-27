"""
Phase 50 Prescription Context Reconstructor & Classification Engine
Categorizes prescription lines into explicit clinical categories:
- PATIENT_METADATA
- PRESCRIBER_METADATA
- SYMPTOM_OR_CLINICAL_NOTE
- MEDICATION_INSTRUCTION
- MEDICINE_CANDIDATE
- NON_MEDICATION_ADVICE
- UNREADABLE_OR_AMBIGUOUS
"""
import re
from typing import Dict, Any, List

PATIENT_PATTERN = r"\b(patient|pt\.?\s*name|age\s*:|sex\s*:|gender|date\s*:|opd|ipd|name\s*:)\b"
PRESCRIBER_PATTERN = r"\b(dr\.|doctor|mbbs|md|ms|dm|mch|dnb|reg\.?\s*no|consultant|physician|hospital|clinic|department|inst of med|street|road|highway|pin\s*:|phone|tel)\b"
SYMPTOM_PATTERN = r"\b(c/o|fever|cough|pain|vomiting|diarrhea|ecg|echo|x-ray|ct scan|mri|blood test|lab report|investigation|diagnosis|bp\s*:|pulse\s*:)\b"
INSTRUCTION_PATTERN = r"\b(after food|before food|with water|stat|sos|1-0-1|1-0-0|0-0-1|1-1-1|bd|od|tds|hs|po|iv|im|for\s*\d+\s*days|x\s*\d+\s*days)\b"
ADVICE_PATTERN = r"\b(diet|rest|warm water|avoid|review|follow up|next visit|thank you)\b"

class PrescriptionContextReconstructor:
    def classify_line(self, text: str) -> str:
        txt_lower = text.strip().lower()
        if not txt_lower or len(txt_lower) < 2:
            return "UNREADABLE_OR_AMBIGUOUS"

        if re.search(PATIENT_PATTERN, txt_lower):
            return "PATIENT_METADATA"
        if re.search(PRESCRIBER_PATTERN, txt_lower):
            return "PRESCRIBER_METADATA"
        if re.search(SYMPTOM_PATTERN, txt_lower):
            return "SYMPTOM_OR_CLINICAL_NOTE"
        if re.search(ADVICE_PATTERN, txt_lower) and not re.search(r"\b(tab|cap|inj|syp|mg|gm|ml)\b", txt_lower):
            return "NON_MEDICATION_ADVICE"
        if re.search(r"\b(tab|cap|inj|syp|ointment|drop|cream)\b", txt_lower) or re.search(r"\b\d+\s*(mg|gm|g|ml|mcg)\b", txt_lower):
            return "MEDICINE_CANDIDATE"
        if re.search(INSTRUCTION_PATTERN, txt_lower):
            return "MEDICATION_INSTRUCTION"
        
        return "MEDICINE_CANDIDATE"

    def process_context(self, lines: List[Dict[str, Any]]) -> Dict[str, Any]:
        patient_info = {}
        doctor_info = {}
        hospital_info = {}
        date_info = {}
        medicine_lines = []
        symptoms_notes = []
        non_med_advice = []
        other_orders = []

        for line in lines:
            txt = line.get("text", "").strip()
            if not txt:
                continue

            category = self.classify_line(txt)
            line["category"] = category

            if category == "PATIENT_METADATA":
                patient_info["raw"] = txt
            elif category == "PRESCRIBER_METADATA":
                if "dr." in txt.lower() or "doctor" in txt.lower():
                    doctor_info["name"] = txt
                else:
                    hospital_info["name"] = txt
            elif category == "SYMPTOM_OR_CLINICAL_NOTE":
                symptoms_notes.append({"line_id": line.get("line_id", ""), "text": txt})
            elif category == "NON_MEDICATION_ADVICE":
                non_med_advice.append({"line_id": line.get("line_id", ""), "text": txt})
            elif category in ("MEDICINE_CANDIDATE", "MEDICATION_INSTRUCTION"):
                medicine_lines.append(line)
            else:
                other_orders.append({"line_id": line.get("line_id", ""), "text": txt, "category": category})

        return {
            "patient": patient_info,
            "doctor": doctor_info,
            "hospital": hospital_info,
            "date": date_info,
            "candidate_medicine_lines": medicine_lines,
            "symptoms_notes": symptoms_notes,
            "non_med_advice": non_med_advice,
            "other_orders": other_orders
        }
