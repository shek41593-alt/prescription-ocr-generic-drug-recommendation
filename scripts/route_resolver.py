import re

ROUTE_MAP = {
    r'\blv\b': 'IV',
    r'\biv\b': 'IV',
    r'\bi\.v\.\b': 'IV',
    r'\bi/v\b': 'IV',
    r'\bim\b': 'IM',
    r'\bsc\b': 'SC',
    r'\bpo\b': 'PO',
    r'\boral\b': 'Oral'
}

def resolve_route_variant(raw_text, dosage_form=""):
    """
    Normalizes route variants and supports dosage-form inference with explicit flag.
    """
    if raw_text and raw_text != "Not detected":
        text = raw_text.strip()
        for pattern, canonical in ROUTE_MAP.items():
            if re.search(pattern, text, flags=re.IGNORECASE):
                return canonical, "ROUTE_RESOLVER", False

    if dosage_form and dosage_form.lower() in ("tab", "tablet", "cap", "capsule"):
        return "Oral", "DOSAGE_FORM_INFERENCE", True

    return raw_text or "Not detected", "EXPLICIT", False
