import re

def normalize_strength_variant(raw_text):
    """
    Normalizes strength spacing and units without inventing non-existent values.
    """
    if not raw_text or raw_text == "Not detected":
        return "Not detected", "EXPLICIT", False

    text = raw_text.strip()
    text = re.sub(r'(\d+)\s*m\s*g\b', r'\1 mg', text, flags=re.IGNORECASE)
    text = re.sub(r'(\d+)\s*g\s*m\b', r'\1 gm', text, flags=re.IGNORECASE)
    text = re.sub(r'(\d+)\s*m\s*l\b', r'\1 ml', text, flags=re.IGNORECASE)
    text = re.sub(r'(\d+)\s*mg\b', r'\1 mg', text, flags=re.IGNORECASE)
    text = re.sub(r'(\d+)\s*gm\b', r'\1 gm', text, flags=re.IGNORECASE)

    is_modified = (text != raw_text.strip())
    return text, "STRENGTH_RESOLVER" if is_modified else "EXPLICIT", is_modified
