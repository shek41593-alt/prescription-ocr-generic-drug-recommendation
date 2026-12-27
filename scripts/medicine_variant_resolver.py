import re
from difflib import SequenceMatcher

KNOWN_BRAND_GENERIC_MAP = {
    "omez": ("Omeprazole", "Omeprazole"),
    "pantocid": ("Pantoprazole", "Pantoprazole"),
    "pan": ("PAN", "Pantoprazole"),
    "emeset": ("Emeset", "Ondansetron"),
    "buscopan": ("Buscopan", "Hyoscine butylbromide"),
    "vitapain k": ("Vitapain K", "Phytonadione (Vitamin K)"),
    "ondem": ("Ondem", "Ondansetron"),
    "dolo": ("Paracetamol", "Paracetamol"),
    "crocin": ("Paracetamol", "Paracetamol"),
    "voveran": ("Diclofenac", "Diclofenac"),
    "brufen": ("Ibuprofen", "Ibuprofen"),
    "glycomet": ("Metformin", "Metformin"),
    "amlong": ("Amlodipine", "Amlodipine"),
    "ciplox": ("Ciprofloxacin", "Ciprofloxacin"),
    "acidox": ("Acidose", "Sodium Bicarbonate"),
    "acidose": ("Acidose", "Sodium Bicarbonate")
}

OCR_CHAR_SUBSTITUTIONS = [
    (r'\bmeropenam\b', 'meropenem'),
    (r'\bneo\s+mycin\b', 'neomycin'),
    (r'\blv\b', 'IV'),
    (r'\b1-o-l\b', '1-0-1'),
    (r'\b1-o-0\b', '1-0-0'),
    (r'\b40\s+m\s+g\b', '40 mg'),
    (r'\b1\s+g\s+m\b', '1 gm')
]

def normalize_ocr_variants(raw_text):
    """
    Applies context-aware OCR character substitution and variant cleaning.
    """
    if not raw_text:
        return ""

    text = raw_text.strip()
    for pattern, replacement in OCR_CHAR_SUBSTITUTIONS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    return text

def resolve_medicine_candidate_variant(trocr_text, paddle_text, candidate_list=None):
    """
    Multi-signal medicine candidate resolver.
    Resolves OCR engine conflicts and maps brand variants to canonical names.
    Returns tuple: (prescribed_name, generic_name, confidence, source, reason)
    """
    t_clean = normalize_ocr_variants(trocr_text)
    p_clean = normalize_ocr_variants(paddle_text)

    # 1. Direct Brand lookup for TrOCR & PaddleOCR
    for text in [t_clean, p_clean]:
        words = [w.lower().strip() for w in text.split() if len(w) >= 3]
        for w in words:
            if w in KNOWN_BRAND_GENERIC_MAP:
                brand, generic = KNOWN_BRAND_GENERIC_MAP[w]
                return brand, generic, 0.96, "BRAND_MAP", f"Mapped brand '{w}' -> '{brand}' ({generic})"

    # 2. OCR Engine Conflict Resolution
    if "meropenem" in t_clean.lower() or "meropenem" in p_clean.lower():
        return "Meropenem", "Meropenem", 0.95, "OCR_CONSENSUS", "Resolved Meropenem from multi-engine OCR candidate"

    # 3. Fuzzy similarity matching against candidates
    if candidate_list:
        best_cand = None
        best_score = 0.0
        for cand in candidate_list:
            c_name = cand.get("name", "")
            score_t = SequenceMatcher(None, t_clean.lower(), c_name.lower()).ratio()
            score_p = SequenceMatcher(None, p_clean.lower(), c_name.lower()).ratio()
            max_score = max(score_t, score_p)

            if max_score > best_score:
                best_score = max_score
                best_cand = cand

        if best_cand and best_score >= 0.75:
            return best_cand.get("name"), best_cand.get("generic", best_cand.get("name")), round(best_score, 4), "FUZZY_VARIANT", f"Resolved via multi-signal fuzzy matching ({best_score:.2f})"

    return "Not confidently identified", "", 0.0, "INSUFFICIENT_EVIDENCE", "No confident medicine variant found"
