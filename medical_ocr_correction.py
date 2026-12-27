import re
import os
import json
import difflib
import pandas as pd
import numpy as np

# ============================================================
# MEDICAL VOCABULARY DICTIONARIES & PATTERNS (PHASE 18)
# ============================================================

DOSAGE_FORMS = [
    "tab", "tablet", "tablets",
    "cap", "capsule", "capsules",
    "inj", "injection", "inj.",
    "syr", "syrup", "susp", "suspension",
    "drops", "cream", "ointment", "oint", "gel", "sachet", "powder"
]

ROUTES = [
    "PO", "IV", "IM", "SC", "SQ", "SL", "ID", "PR",
    "topical", "oral", "intramuscular", "intravenous", "subcutaneous"
]

ROUTE_MAP = {
    "IV": "IV", "LV": "IV", "IV.": "IV", "I.V.": "IV", "I/V": "IV", "INTRAVENOUS": "IV",
    "IM": "IM", "I.M.": "IM", "I/M": "IM", "INTRAMUSCULAR": "IM",
    "PO": "PO", "P.O.": "PO", "ORAL": "Oral",
    "SC": "SC", "S.C.": "SC", "SQ": "SC", "SUBCUTANEOUS": "Subcutaneous"
}

FREQUENCIES = [
    "OD", "BD", "BID", "TDS", "TID", "QID", "SOS", "STAT", "HS", "QHS", "PRN",
    "1-0-0", "0-1-0", "0-0-1", "1-0-1", "1-1-1", "1-1-0", "0-1-1", "1-1-1-1"
]

STRENGTH_UNITS = r'(?:mg|gm|g|gram|grams|mcg|ml|mL|kg|iu|%)(?:\/\d+\s*(?:ml|mg|gm|g))?'

STRENGTH_PATTERNS = re.compile(
    r'\b(\d+(?:\.\d+)?\s*' + STRENGTH_UNITS + r')\b',
    re.IGNORECASE
)

IV_FLUID_PATTERNS = re.compile(
    r'\b(ivf\s+ns|ivf|normal\s+saline|ringer\s+lactate|rl|dns|d5|ns)\b',
    re.IGNORECASE
)

RATE_PATTERNS = re.compile(
    r'(@?\s*\d+(?:\.\d+)?\s*ml\s*\/\s*hr)\b',
    re.IGNORECASE
)

DURATION_PATTERNS = re.compile(
    r'\b(?:for|x|×)?\s*(\d+)\s*(days?|wks?|weeks?|months?|d)\b',
    re.IGNORECASE
)

QUANTITY_PATTERNS = re.compile(
    r'\b(?:x|×|no\.|#)\s*(\d+)\b|\b(\d+)\s*(?:tabs?|tablets?|caps?|capsules?|bottles?)\b',
    re.IGNORECASE
)

# Local cache for brand-generic mappings
_BRAND_GENERIC_MAP = None

def _load_brand_generic_map():
    global _BRAND_GENERIC_MAP
    if _BRAND_GENERIC_MAP is not None:
        return _BRAND_GENERIC_MAP
        
    bmap = {}
    lex_path = os.path.join(r"E:\Trocr", "data", "medicine_lexicon.json")
    if os.path.exists(lex_path):
        try:
            with open(lex_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data:
                    cname = item.get("canonical_name", "")
                    gname = item.get("generic_name", cname)
                    aliases = item.get("aliases", [])
                    for a in aliases:
                        bmap[a.lower().strip()] = {
                            "brand_name": cname,
                            "generic_name": gname
                        }
                    bmap[cname.lower().strip()] = {
                        "brand_name": cname,
                        "generic_name": gname
                    }
        except Exception as e:
            print(f"Warning loading brand-generic map: {e}")
    _BRAND_GENERIC_MAP = bmap
    return bmap

def normalize_medical_ocr_text(text):
    """
    Context-aware medical OCR normalization.
    Fixes handwriting OCR artifacts safely without corrupting non-medical words.
    """
    if not text or not isinstance(text, str):
        return ""
        
    s = text.strip()
    s = s.replace('\u2013', '-').replace('\u2014', '-').replace('\u00d7', 'x')
    
    # 1. Spacing fixes for medical strength units
    s = re.sub(r'\b(\d+)\s*m\s*g\b', r'\1 mg', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(\d+)\s*g\s*m\b', r'\1 gm', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(\d+)\s*m\s*c\s*g\b', r'\1 mcg', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(\d+)\s*m\s*l\b', r'\1 ml', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(\d+)\s*gram\b', r'\1 g', s, flags=re.IGNORECASE)
    
    # 2. Schedule code OCR artifact fixes (e.g., 1-o-1 -> 1-0-1, l-0-l -> 1-0-1)
    s = re.sub(r'\b[1lI]\s*[-–\.]\s*[oO0]\s*[-–\.]\s*[1lI]\b', '1-0-1', s)
    s = re.sub(r'\b[1lI]\s*[-–\.]\s*[oO0]\s*[-–\.]\s*[oO0]\b', '1-0-0', s)
    s = re.sub(r'\b[oO0]\s*[-–\.]\s*[1lI]\s*[-–\.]\s*[oO0]\b', '0-1-0', s)
    s = re.sub(r'\b[oO0]\s*[-–\.]\s*[oO0]\s*[-–\.]\s*[1lI]\b', '0-0-1', s)
    s = re.sub(r'\b[1lI]\s*[-–\.]\s*[1lI]\s*[-–\.]\s*[1lI]\b', '1-1-1', s)
    s = re.sub(r'\b[1lI]\s*[-–\.]\s*[1lI]\s*[-–\.]\s*[oO0]\b', '1-1-0', s)
    s = re.sub(r'\b[oO0]\s*[-–\.]\s*[1lI]\s*[-–\.]\s*[1lI]\b', '0-1-1', s)
    
    # 3. Route token OCR artifact fixes (lV -> IV, I.V. -> IV)
    s = re.sub(r'\b(lV|Iv|iv|I\.V\.|I/V)\b', 'IV', s)
    s = re.sub(r'\b(I\.M\.|I/M|im)\b', 'IM', s)
    s = re.sub(r'\b(P\.O\.|P/O|po)\b', 'PO', s)
    
    # 4. Dosage form normalization
    s = re.sub(r'\binj(?:ection)?(?:\.|\b)', 'Inj.', s, flags=re.IGNORECASE)
    s = re.sub(r'\btab(?:let|lets)?(?:\.|\b)', 'Tab.', s, flags=re.IGNORECASE)
    s = re.sub(r'\bcap(?:sule|sules)?(?:\.|\b)', 'Cap.', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(?:syp|syr|syrup|susp(?:ension)?)(?:\.|\b)', 'Syp.', s, flags=re.IGNORECASE)
    
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def get_frequency_display(freq_code):
    """
    Returns patient-friendly semantic interpretation for prescription schedule codes.
    """
    if not freq_code:
        return "Not detected"
    code = freq_code.upper().strip()
    if code == "1-0-1":
        return "Morning: 1 · Afternoon: 0 · Night: 1"
    elif code == "1-0-0":
        return "Morning: 1 · Afternoon: 0 · Night: 0"
    elif code == "0-1-0":
        return "Morning: 0 · Afternoon: 1 · Night: 0"
    elif code == "0-0-1":
        return "Morning: 0 · Afternoon: 0 · Night: 1"
    elif code == "1-1-0":
        return "Morning: 1 · Afternoon: 1 · Night: 0"
    elif code == "1-1-1":
        return "Morning: 1 · Afternoon: 1 · Night: 1"
    elif code == "0-1-1":
        return "Morning: 0 · Afternoon: 1 · Night: 1"
    elif code == "1-1-1-1":
        return "4 times daily (Morning: 1 · Afternoon: 1 · Evening: 1 · Night: 1)"
    elif code == "OD":
        return "Once daily (Morning: 1 · Afternoon: 0 · Night: 0)"
    elif code in ("BD", "BID"):
        return "Twice daily (Morning: 1 · Afternoon: 0 · Night: 1)"
    elif code in ("TDS", "TID"):
        return "Three times daily (Morning: 1 · Afternoon: 1 · Night: 1)"
    elif code == "QID":
        return "Four times daily"
    elif code in ("SOS", "PRN"):
        return "As needed"
    elif code == "STAT":
        return "Immediately"
    elif code in ("HS", "QHS"):
        return "At bedtime"
    return code

def extract_tokens_from_line(raw_text):
    """
    Phase 18 Context-Aware Prescription Line Parser.
    Extracts dosage_form, strength, route, frequency, frequency_display, duration, quantity, rate.
    Isolates medicine candidate text reliably.
    """
    if not raw_text or not isinstance(raw_text, str):
        return {
            "raw_ocr": "",
            "normalized_ocr": "",
            "dosage_form": "",
            "strength": "Not detected",
            "route": "Not detected",
            "frequency": "Not detected",
            "frequency_display": "Not detected",
            "duration": "Not detected",
            "quantity": "Not detected",
            "rate": "",
            "is_iv_fluid": False,
            "medicine_candidate_text": ""
        }
        
    norm_text = normalize_medical_ocr_text(raw_text)
    working_text = norm_text
    
    # 1. Rate (e.g. @ 75 ml/hr) - Extract FIRST so 75 ml isn't grabbed as strength!
    rate = ""
    m_rate = RATE_PATTERNS.search(working_text)
    if m_rate:
        rate = m_rate.group(1).strip()
        working_text = working_text.replace(m_rate.group(0), " ")
        
    # 2. Duration (e.g. for 5 days, x 3 days) - Extract BEFORE strength so 5 days isn't lost
    duration = "Not detected"
    m_dur = DURATION_PATTERNS.search(working_text)
    if m_dur:
        duration = f"{m_dur.group(1)} {m_dur.group(2).lower()}"
        working_text = working_text.replace(m_dur.group(0), " ")
        
    # 3. Quantity (e.g. x 10, #10, 10 tablets)
    quantity = "Not detected"
    m_qty = QUANTITY_PATTERNS.search(working_text)
    if m_qty:
        qty_num = m_qty.group(1) or m_qty.group(2)
        if qty_num:
            quantity = qty_num
            working_text = working_text.replace(m_qty.group(0), " ")

    # 4. Strength (e.g. 1 gm, 40 mg, 10 mg)
    strength = "Not detected"
    m_str = re.search(r'(\d+(?:\.\d+)?\s*(?:mg|gm|g|mcg|ml|iu|%))\b', working_text, re.IGNORECASE)
    if m_str:
        strength = m_str.group(1).strip()
        working_text = working_text.replace(m_str.group(0), " ")
        
    # 5. Dosage Form (e.g. Inj., Tab., Cap.)
    dosage_form = ""
    m_form = re.search(r'\b(?:inj|tab|cap|syp|injection|tablet|capsule|syrup|suspension|drops|cream|ointment|gel|powder)(?:\.|\b)', working_text, re.IGNORECASE)
    if m_form:
        dosage_form = m_form.group(0).title()
        working_text = working_text.replace(m_form.group(0), " ")

    # 6. Route (e.g. IV, IM, PO, Oral)
    route = "Not detected"
    m_route = re.search(r'\b(IV|IM|PO|SC|SQ|SL|ID|PR|Topical|Oral|Intravenous|Intramuscular|Subcutaneous)\b', working_text, re.IGNORECASE)
    if m_route:
        raw_r = m_route.group(1).upper()
        route = ROUTE_MAP.get(raw_r, raw_r)
        working_text = working_text.replace(m_route.group(0), " ")
    elif dosage_form in ("Tab.", "Cap.", "Tablet", "Capsule", "Tab", "Cap", "Syp.", "Syrup"):
        route = "Oral"
        
    # 7. Frequency (e.g. 1-0-1, OD, BD, SOS)
    frequency = "Not detected"
    freq_disp = "Not detected"
    m_freq = re.search(r'\b(1-0-0|0-1-0|0-0-1|1-0-1|1-1-1|1-1-0|0-1-1|1-1-1-1|OD|BD|BID|TDS|TID|QID|SOS|STAT|HS|QHS|PRN)\b', working_text, re.IGNORECASE)
    if m_freq:
        frequency = m_freq.group(1).upper()
        freq_disp = get_frequency_display(frequency)
        working_text = working_text.replace(m_freq.group(0), " ")
        
    # 8. Check IV Fluid
    m_ivf = IV_FLUID_PATTERNS.search(norm_text)
    is_iv_fluid = bool(m_ivf)
    if is_iv_fluid and m_ivf:
        working_text = working_text.replace(m_ivf.group(0), " ")
        
    # Isolate remaining medicine candidate text
    candidate_clean = re.sub(r'[^\w\s]', ' ', working_text)
    candidate_clean = re.sub(r'\s+', ' ', candidate_clean).strip()
    
    return {
        "raw_ocr": raw_text,
        "normalized_ocr": norm_text,
        "dosage_form": dosage_form,
        "strength": strength,
        "route": route,
        "frequency": frequency,
        "frequency_display": freq_disp,
        "duration": duration,
        "quantity": quantity,
        "rate": rate,
        "is_iv_fluid": is_iv_fluid,
        "medicine_candidate_text": candidate_clean
    }

def lookup_medicine_with_context(medicine_candidate_text, index_df=None):
    """
    Searches the Indian medicine database specifically on the isolated candidate text
    and returns brand + generic relationship details + active ingredient composition.
    """
    if not medicine_candidate_text:
        return {
            "matched_brand": "",
            "matched_generic": "",
            "composition": "",
            "confidence": 0.0,
            "top_candidates": [],
            "multi_formulations_exist": False
        }
        
    cand_norm = medicine_candidate_text.lower().strip()
    bmap = _load_brand_generic_map()
    
    # Exact alias match in brand-generic map
    if cand_norm in bmap:
        res = bmap[cand_norm]
        comp = res.get("composition", res["generic_name"])
        return {
            "matched_brand": res["brand_name"],
            "matched_generic": res["generic_name"],
            "composition": comp,
            "confidence": 0.98,
            "top_candidates": [{"name": res["brand_name"], "score": 0.98}],
            "multi_formulations_exist": False
        }
        
    best_match_brand = ""
    best_match_generic = ""
    best_match_comp = ""
    best_score = 0.0
    candidates = []
    
    for key, val in bmap.items():
        ratio = difflib.SequenceMatcher(None, cand_norm, key).ratio()
        if ratio > best_score:
            best_score = ratio
            best_match_brand = val["brand_name"]
            best_match_generic = val["generic_name"]
            best_match_comp = val.get("composition", val["generic_name"])
        if ratio >= 0.35:
            candidates.append({"name": val["brand_name"], "score": round(ratio, 4)})
            
    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)[:3]
    
    return {
        "matched_brand": best_match_brand if best_score >= 0.72 else "",
        "matched_generic": best_match_generic if best_score >= 0.72 else "",
        "composition": best_match_comp if best_score >= 0.72 else "",
        "confidence": round(best_score, 4),
        "top_candidates": candidates,
        "multi_formulations_exist": False
    }

def calculate_field_confidences(cand_res, parsed_tokens):
    """
    Computes independent field-level confidence scores.
    Overall confidence is computed without hiding low-confidence fields behind a high medicine score.
    """
    med_conf = cand_res.get("confidence", 0.0)
    str_conf = 0.98 if parsed_tokens.get("strength") != "Not detected" else 0.0
    route_conf = 0.99 if parsed_tokens.get("route") != "Not detected" else 0.0
    freq_conf = 0.98 if parsed_tokens.get("frequency") != "Not detected" else 0.0
    dur_conf = 0.96 if parsed_tokens.get("duration") != "Not detected" else 0.0
    qty_conf = 0.95 if parsed_tokens.get("quantity") != "Not detected" else 0.0
    
    present_confs = [med_conf]
    if str_conf > 0: present_confs.append(str_conf)
    if route_conf > 0: present_confs.append(route_conf)
    if freq_conf > 0: present_confs.append(freq_conf)
    if dur_conf > 0: present_confs.append(dur_conf)
    if qty_conf > 0: present_confs.append(qty_conf)
    
    overall = float(np.mean(present_confs)) if present_confs else med_conf
    
    return {
        "medicine_confidence": round(med_conf, 4),
        "strength_confidence": round(str_conf, 4),
        "route_confidence": round(route_conf, 4),
        "frequency_confidence": round(freq_conf, 4),
        "duration_confidence": round(dur_conf, 4),
        "quantity_confidence": round(qty_conf, 4),
        "overall_confidence": round(overall, 4)
    }
