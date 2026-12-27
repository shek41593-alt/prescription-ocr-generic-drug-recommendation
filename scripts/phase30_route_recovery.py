import re

ROUTE_PATTERNS = {
    r'\blv\b': 'IV',
    r'\biv\b': 'IV',
    r'\bi\.v\.\b': 'IV',
    r'\bi/v\b': 'IV',
    r'\bim\b': 'IM',
    r'\bsc\b': 'SC',
    r'\bsq\b': 'SQ',
    r'\bpo\b': 'PO',
    r'\boral\b': 'Oral',
    r'\bsl\b': 'SL',
    r'\btopical\b': 'Topical'
}

def recover_route_field(raw_text, dosage_form=""):
    """
    Targeted route recovery with explicit vs inferred provenance separation.
    Returns (recovered_route, provenance, method, confidence).
    """
    if raw_text and raw_text != "Not detected":
        text = raw_text.strip()
        for pattern, canonical in ROUTE_PATTERNS.items():
            if re.search(pattern, text, flags=re.IGNORECASE):
                return canonical, "RECOVERED", "ROUTE_CHARACTER_NORMALIZATION", 0.95

    if dosage_form and dosage_form.lower() in ("tab", "tablet", "cap", "capsule"):
        return "Oral", "INFERRED", "DOSAGE_FORM_CONTEXT", 0.85

    return raw_text or "Not detected", "EXPLICIT", "EXPLICIT_OCR", 0.90
