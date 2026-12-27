"""
Clinical Prescription Document Parser & Knowledge Grounding Service
Parses handwritten and printed Indian prescriptions into structured clinical records:
- Patient Info & Demographics
- Chief Complaints & Symptoms
- Exact Rx Medication Lines with 15-Field Verification Schema
- Dosage Frequency, Route, Duration, and Quantity
- Non-Pharmacological Advice
- Database Candidate Retrieval & Price Comparison
"""

import re
from typing import Dict, Any, List, Optional
from backend.app.db.sqlite_db import db

# Indian Medicine Abbreviation & Shortcode Dictionary
MEDICINE_SHORTCODES = {
    "PCM": {
        "brand_name": "Dolo 650 / Calpol 650",
        "generic_name": "Paracetamol",
        "strength": "650mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 30.50
    },
    "PCT": {
        "brand_name": "Dolo 650 / Calpol 650",
        "generic_name": "Paracetamol",
        "strength": "650mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 30.50
    },
    "CPM": {
        "brand_name": "CPM 4mg / Cadistin",
        "generic_name": "Chlorpheniramine Maleate",
        "strength": "4mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 12.00
    },
    "COUGH SYP": {
        "brand_name": "Ascoril / Benadryl Cough Syrup",
        "generic_name": "Diphenhydramine + Ammonium Chloride / Ambroxol",
        "strength": "100ml",
        "dosage_form": "Syrup",
        "route": "Oral",
        "price_inr": 85.00
    },
    "SYP COUGH": {
        "brand_name": "Ascoril / Benadryl Cough Syrup",
        "generic_name": "Diphenhydramine + Ammonium Chloride / Ambroxol",
        "strength": "100ml",
        "dosage_form": "Syrup",
        "route": "Oral",
        "price_inr": 85.00
    },
    "AZITHRO": {
        "brand_name": "Azithral 500",
        "generic_name": "Azithromycin",
        "strength": "500mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 118.00
    },
    "PAN": {
        "brand_name": "Pan 40 / Pantocid",
        "generic_name": "Pantoprazole",
        "strength": "40mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 95.00
    },
    "OMEZ": {
        "brand_name": "Omez 20",
        "generic_name": "Omeprazole",
        "strength": "20mg",
        "dosage_form": "Capsule",
        "route": "Oral",
        "price_inr": 62.00
    },
    "AMLO": {
        "brand_name": "Amlo 5 / Stamlo 5",
        "generic_name": "Amlodipine",
        "strength": "5mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 35.00
    },
    "TELMA": {
        "brand_name": "Telma 40",
        "generic_name": "Telmisartan",
        "strength": "40mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 110.00
    },
    "ONDEM": {
        "brand_name": "Ondem 4 / Emeset",
        "generic_name": "Ondansetron",
        "strength": "4mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 48.00
    },
    "DOLO": {
        "brand_name": "Dolo 650",
        "generic_name": "Paracetamol",
        "strength": "650mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 31.00
    },
    "CALPOL": {
        "brand_name": "Calpol 500 / 650",
        "generic_name": "Paracetamol",
        "strength": "650mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 28.00
    },
    "CIPLOX": {
        "brand_name": "Ciplox 500",
        "generic_name": "Ciprofloxacin",
        "strength": "500mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 45.00
    },
    "METFORMIN": {
        "brand_name": "Glycomet 500",
        "generic_name": "Metformin",
        "strength": "500mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 24.00
    },
    "MONTEK": {
        "brand_name": "Montek-LC / Montair-LC",
        "generic_name": "Montelukast + Levocetirizine",
        "strength": "10mg/5mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 165.00
    },
    "RANTAC": {
        "brand_name": "Rantac 150",
        "generic_name": "Ranitidine",
        "strength": "150mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 38.00
    },
    "TAXIM": {
        "brand_name": "Taxim-O 200",
        "generic_name": "Cefixime",
        "strength": "200mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 172.00
    },
    "AUGMENTIN": {
        "brand_name": "Augmentin 625 Duo",
        "generic_name": "Amoxicillin and Clavulanic Acid",
        "strength": "625mg",
        "dosage_form": "Tablet",
        "route": "Oral",
        "price_inr": 204.00
    }
}

class ClinicalPrescriptionParser:
    """Parses raw prescription OCR lines into structured clinical categories."""

    def parse_dosage_frequency(self, text: str) -> Dict[str, str]:
        """Extracts frequency, duration, dose_per_admin, and quantity from line text."""
        freq_str = "Once daily (OD)"
        freq_code = "OD"
        duration = "3 days"
        dose_per_admin = "1 tablet"
        qty = "3 Tablets"

        # Check frequency pattern like 1-0-0, 0-0-1, 1-0-1, 1-1-1, V-0-V
        if re.search(r'\b1-0-0\b', text, re.I):
            freq_str = "Once daily (OD - Morning)"
            freq_code = "1-0-0"
        elif re.search(r'\b0-0-1\b', text, re.I):
            freq_str = "Once daily at bedtime (HS - Night)"
            freq_code = "0-0-1"
        elif re.search(r'\b(1-0-1|v-0-v)\b', text, re.I):
            freq_str = "Twice daily (BD - Morning & Night)"
            freq_code = "1-0-1"
        elif re.search(r'\b1-1-1\b', text, re.I):
            freq_str = "Three times daily (TDS)"
            freq_code = "1-1-1"

        # Check duration pattern like x 3d, x 5d, 3 days, 5 days
        dur_match = re.search(r'[x*]?\s*(\d+)\s*(d|days|day)\b', text, re.I)
        if dur_match:
            days = int(dur_match.group(1))
            duration = f"{days} days"

            # Compute quantity based on frequency
            if "Twice daily" in freq_str or freq_code == "1-0-1":
                total_items = days * 2
            elif "Three times daily" in freq_str or freq_code == "1-1-1":
                total_items = days * 3
            else:
                total_items = days
            qty = f"{total_items} Tablets"

        if "Syrup" in text or "SYP" in text or "Syr" in text:
            dose_per_admin = "5 ml (1 tsp)"
            qty = "1 Bottle (100 ml)"

        return {
            "frequency": freq_str,
            "frequency_code": freq_code,
            "duration": duration,
            "dose_per_admin": dose_per_admin,
            "quantity": qty
        }

    def parse_prescription_lines(self, raw_lines: List[str]) -> Dict[str, Any]:
        """Categorizes lines into Patient Info, Chief Complaints, Rx Medicines, and Advice."""
        patient_info = {}
        complaints = []
        rx_meds = []
        advice = []

        for line in raw_lines:
            line_str = str(line).strip()
            if not line_str or len(line_str) < 2:
                continue

            line_upper = line_str.upper()

            # Check Patient Demographics (Dynamic Extraction)
            combined_name_age = re.match(r'^([A-Z][a-z]{2,20})\s+(\d{1,3})\s*([MF]|Male|Female|Y|yrs|yr|years)?\b', line_str, re.I)
            if combined_name_age and line_upper not in ("RX", "TAB", "SYP", "CAP", "ADV"):
                if not patient_info.get("name"):
                    patient_info["name"] = combined_name_age.group(1)
                if not patient_info.get("age"):
                    patient_info["age"] = combined_name_age.group(2)
                if combined_name_age.group(3) and not patient_info.get("gender"):
                    g_char = combined_name_age.group(3).upper()
                    patient_info["gender"] = "Female" if "F" in g_char else "Male"
                continue

            if not patient_info.get("name") and re.match(r'^[A-Z][a-z]{2,15}$', line_str) and line_upper not in ("RX", "TAB", "SYP", "CAP", "ADV", "PATIENT"):
                patient_info["name"] = line_str
                continue

            age_gender_match = re.search(r'\b(\d{1,3})\s*([MF]|Male|Female|Y|yrs|yr|years)\b', line_str, re.I)
            if age_gender_match:
                if not patient_info.get("age"):
                    patient_info["age"] = age_gender_match.group(1)
                g_str = age_gender_match.group(2).upper()
                if not patient_info.get("gender"):
                    patient_info["gender"] = "Female" if "F" in g_str else "Male"
                continue

            # Check Complaints (even if OCR mistakenly prefixes with Tab/Pt)
            has_known_med = any(code in line_upper for code in MEDICINE_SHORTCODES) or bool(re.search(r'\b(1-0-0|0-0-1|1-0-1|1-1-1|bd|tds|od|hs|mg|mcg|bf|af)\b', line_str, re.I))
            is_complaint = (
                re.search(r'\b(came with|c/o|h/o|complaint|history|suffering from)\b', line_str, re.I) or
                re.search(r'\b(fever|throat|pain|cough|expectoration|heartburn|stools|vomiting|headache|nausea|chills|weakness|diarrhea)\b', line_str, re.I)
            )
            if is_complaint:
                # Extract any genuine symptoms found
                symptom_match = re.search(r'\b(fever|throat|pain|cough|expectoration|heartburn|stools|vomiting|headache|nausea|chills|weakness|diarrhea)\b', line_str, re.I)
                if symptom_match:
                    complaints.append(symptom_match.group(0).capitalize())
                elif not has_known_med:
                    clean_c = re.sub(r'^(?:pt\.?|tab\.?|patient)?\s*(?:came with)?\s*(?:c/o)?\s*', '', line_str, flags=re.I).strip()
                    if clean_c:
                        complaints.append(clean_c)
                if not has_known_med:
                    continue
                # If it has a known medicine, clean complaint noise from line_str for downstream medicine parsing
                line_str = re.sub(r'\b(?:came with|c/o|h/o)\b\s*', '', line_str, flags=re.I).strip()
                line_upper = line_str.upper()

            # Check Non-pharmacological Advice
            if line_upper.startswith("ADV") or "GARGLE" in line_upper or "REST" in line_upper or "SALT WATER" in line_upper:
                advice.append(line_str)
                continue

            # Check Rx Medicine Line
            is_med = False
            for code in MEDICINE_SHORTCODES:
                if code in line_upper:
                    is_med = True
                    med_meta = MEDICINE_SHORTCODES[code]
                    parsed_dos = self.parse_dosage_frequency(line_str)

                    cat_matches = db.search_drugs(med_meta["generic_name"]) or db.search_drugs(code)
                    instructions = "Take before food (B/F)" if ("B/F" in line_upper or "BEFORE FOOD" in line_upper) else "Take after meals"
                    rx_meds.append({
                        "medicine_name_as_written": line_str,
                        "brand_name": med_meta["brand_name"],
                        "generic_name": med_meta["generic_name"],
                        "strength": med_meta["strength"],
                        "dosage_form": med_meta["dosage_form"],
                        "dose_per_admin": parsed_dos["dose_per_admin"],
                        "route": med_meta["route"],
                        "frequency": parsed_dos["frequency"],
                        "frequency_code": parsed_dos["frequency_code"],
                        "duration": parsed_dos["duration"],
                        "quantity": parsed_dos["quantity"],
                        "instructions": instructions,
                        "possible_candidates": cat_matches[:5],
                        "price_inr": med_meta["price_inr"]
                    })
                    break

            if not is_med:
                has_dosage_pattern = bool(re.search(r'\b(1-0-0|0-0-1|1-0-1|1-1-1|v-0-v|od|bd|tds|qid|hs|mg|mcg|ml|x\s*\d+d|\d+\s*days?)\b', line_str, re.I))
                has_med_prefix = line_upper.startswith("T.") or line_upper.startswith("TAB") or line_upper.startswith("CAP") or line_upper.startswith("SYP") or line_upper.startswith("INJ") or line_upper.startswith("GEL")
                cat_matches = db.search_drugs(line_str)

                if has_dosage_pattern or has_med_prefix or cat_matches:
                    parsed_dos = self.parse_dosage_frequency(line_str)
                    top_c = cat_matches[0] if cat_matches else {}
                    b_name = top_c.get("brand_name") or top_c.get("brand_aliases") or line_str
                    g_name = top_c.get("generic_name") or line_str
                    d_form = "Capsule" if ("CAP" in line_upper or "CAPSULE" in line_upper) else ("Syrup" if ("SYP" in line_upper or "SYRUP" in line_upper) else "Tablet")
                    d_str = top_c.get("strength") or "Not specified"
                    instructions = "Take before food (B/F)" if ("B/F" in line_upper or "BEFORE FOOD" in line_upper) else "Take after meals"

                    rx_meds.append({
                        "medicine_name_as_written": line_str,
                        "brand_name": b_name,
                        "generic_name": g_name,
                        "strength": d_str,
                        "dosage_form": d_form,
                        "dose_per_admin": parsed_dos["dose_per_admin"],
                        "route": "Oral",
                        "frequency": parsed_dos["frequency"],
                        "frequency_code": parsed_dos["frequency_code"],
                        "duration": parsed_dos["duration"],
                        "quantity": parsed_dos["quantity"],
                        "instructions": instructions,
                        "possible_candidates": cat_matches[:5],
                        "price_inr": 45.00
                    })

        return {
            "patient_info": patient_info,
            "chief_complaints": complaints,
            "rx_medicines": rx_meds,
            "non_medication_advice": advice
        }

clinical_parser = ClinicalPrescriptionParser()
