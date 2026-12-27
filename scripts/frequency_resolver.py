import re

FREQ_MAP = {
    r'\bl-0-l\b': '1-0-1',
    r'\b1-o-l\b': '1-0-1',
    r'\bl-o-l\b': '1-0-1',
    r'\b1-o-0\b': '1-0-0',
    r'\b0-l-0\b': '0-1-0',
    r'\bI-O-I\b': '1-0-1',
    r'\b1-1-1\b': '1-1-1',
    r'\b1-0-0\b': '1-0-0',
    r'\b0-1-0\b': '0-1-0',
    r'\b0-0-1\b': '0-0-1'
}

def resolve_frequency_variant(raw_text):
    """
    Normalizes OCR confusion in frequency codes when prescription context is established.
    """
    if not raw_text:
        return "Not detected", "EXPLICIT", False

    text = raw_text.strip()
    for pattern, canonical in FREQ_MAP.items():
        if re.search(pattern, text, flags=re.IGNORECASE):
            return canonical, "FREQUENCY_RESOLVER", True

    u_text = text.upper()
    if u_text in ("OD", "BD", "BID", "TDS", "TID", "QID", "SOS", "STAT", "HS", "PRN"):
        return u_text, "EXPLICIT", False

    return text, "EXPLICIT", False
