import re

FREQ_CONFUSION_MAP = {
    r'\b1-o-1\b': '1-0-1',
    r'\bl-o-l\b': '1-0-1',
    r'\b1-0-l\b': '1-0-1',
    r'\bl-0-l\b': '1-0-1',
    r'\bI-0-I\b': '1-0-1',
    r'\b1–0–1\b': '1-0-1',
    r'\b1\s*/\s*0\s*/\s*1\b': '1-0-1',
    r'\b1\.0\.1\b': '1-0-1',
    r'\b1\s+0\s+1\b': '1-0-1',
    r'\b1-o-0\b': '1-0-0',
    r'\b0-l-0\b': '0-1-0',
    r'\b0-0-l\b': '0-0-1'
}

def recover_frequency_field(raw_text):
    """
    Targeted frequency recovery for OCR confusion variants.
    Returns (recovered_value, provenance, method, confidence).
    """
    if not raw_text or raw_text == "Not detected":
        return "Not detected", "EXPLICIT", "NONE", 0.0

    text = raw_text.strip()
    for pattern, canonical in FREQ_CONFUSION_MAP.items():
        if re.search(pattern, text, flags=re.IGNORECASE):
            return canonical, "RECOVERED", "OCR_CHARACTER_CONFUSION", 0.96

    u_text = text.upper()
    if u_text in ("OD", "BD", "BID", "TDS", "TID", "QID", "SOS", "HS", "STAT", "1-0-0", "0-1-0", "0-0-1", "1-0-1", "1-1-1"):
        return u_text, "EXPLICIT", "STANDARD_SCHEDULE_MATCH", 0.98

    return text, "EXPLICIT", "EXPLICIT_OCR", 0.90
