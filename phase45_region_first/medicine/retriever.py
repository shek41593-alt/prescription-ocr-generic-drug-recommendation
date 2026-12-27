"""
Medicine Knowledge Retriever & Lexicon Lookup
"""
import json
import os
from typing import Dict, Any, List
from difflib import SequenceMatcher

DEFAULT_MEDICINE_LEXICON = [
    "Augmentin 625mg", "Paracetamol 500mg", "Amoxicillin 500mg", "Pan 40mg",
    "Pantoprazole 40mg", "Dolo 650mg", "Azithromycin 500mg", "Cefixime 200mg",
    "Ciprofloxacin 500mg", "Metformin 500mg", "Telmisartan 40mg", "Atorvastatin 10mg",
    "Cetirizine 10mg", "Ibuprofen 40mg", "Ranitidine 150mg", "Rabeprazole 20mg",
    "Doxycycline 100mg", "Hydrocortisone 100mg", "Budecort", "Ipravent"
]

class MedicineRetriever:
    def __init__(self, lexicon_path: str = "backend/medicine_lexicon.json"):
        self.lexicon = DEFAULT_MEDICINE_LEXICON
        if os.path.exists(lexicon_path):
            try:
                with open(lexicon_path, "r") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self.lexicon = data
            except Exception:
                pass

    def retrieve(self, ocr_text: str, threshold: float = 0.6) -> Dict[str, Any]:
        if not ocr_text or not ocr_text.strip():
            return {
                "ocr_text": "",
                "candidate_medicine": "",
                "generic": "UNKNOWN",
                "composition": "UNKNOWN",
                "strength": "UNKNOWN",
                "similarity": 0.0,
                "evidence": []
            }

        best_match = ""
        best_sim = 0.0

        for med in self.lexicon:
            sim = SequenceMatcher(None, ocr_text.lower(), med.lower()).ratio()
            if sim > best_sim:
                best_sim = sim
                best_match = med

        if best_sim >= threshold:
            return {
                "ocr_text": ocr_text,
                "candidate_medicine": best_match,
                "generic": best_match.split()[0],
                "composition": best_match.split()[0] + " Active Formulation",
                "strength": best_match.split()[-1] if any(c.isdigit() for c in best_match) else "Standard",
                "similarity": round(best_sim, 3),
                "evidence": ["Medicine Lexicon String Similarity"]
            }
        else:
            return {
                "ocr_text": ocr_text,
                "candidate_medicine": "UNKNOWN",
                "generic": "UNKNOWN",
                "composition": "UNKNOWN",
                "strength": "UNKNOWN",
                "similarity": round(best_sim, 3),
                "evidence": []
            }
