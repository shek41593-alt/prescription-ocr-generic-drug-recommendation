import re

def recover_strength_field(raw_text):
    """
    Targeted strength recovery for numeric-unit patterns.
    Returns (recovered_strength, provenance, method, confidence).
    """
    if not raw_text or raw_text == "Not detected":
        return "Not detected", "EXPLICIT", "NONE", 0.0

    text = raw_text.strip()

    # Reject schedule codes or simple counts
    if re.match(r'^\d+-\d+-\d+$', text) or text.endswith("tablets"):
        return "Not detected", "EXPLICIT", "REJECTED_NON_STRENGTH", 0.0

    # Normalize numeric unit spacing
    norm_text = re.sub(r'(\d+)\s*m\s*g\b', r'\1 mg', text, flags=re.IGNORECASE)
    norm_text = re.sub(r'(\d+)\s*g\s*m\b', r'\1 gm', norm_text, flags=re.IGNORECASE)
    norm_text = re.sub(r'(\d+)\s*m\s*l\b', r'\1 ml', norm_text, flags=re.IGNORECASE)
    norm_text = re.sub(r'(\d+)\s*mg\b', r'\1 mg', norm_text, flags=re.IGNORECASE)
    norm_text = re.sub(r'(\d+)\s*gm\b', r'\1 gm', norm_text, flags=re.IGNORECASE)

    is_modified = (norm_text != text)
    prov = "RECOVERED" if is_modified else "EXPLICIT"
    method = "NUMERIC_UNIT_SPACING_NORMALIZATION" if is_modified else "EXPLICIT_OCR"

    return norm_text, prov, method, 0.95 if is_modified else 0.92
