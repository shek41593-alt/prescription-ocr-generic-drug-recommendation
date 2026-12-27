import re

DOSAGE_FORM_ROUTE_MAP = {
    "tab": {"route": "Oral", "confidence": 0.88, "evidence": "Inferred from dosage form 'Tab.'"},
    "tablet": {"route": "Oral", "confidence": 0.90, "evidence": "Inferred from dosage form 'Tablet'"},
    "cap": {"route": "Oral", "confidence": 0.88, "evidence": "Inferred from dosage form 'Cap.'"},
    "capsule": {"route": "Oral", "confidence": 0.90, "evidence": "Inferred from dosage form 'Capsule'"},
    "syp": {"route": "Oral", "confidence": 0.88, "evidence": "Inferred from dosage form 'Syp.'"},
    "syrup": {"route": "Oral", "confidence": 0.90, "evidence": "Inferred from dosage form 'Syrup'"},
    "susp": {"route": "Oral", "confidence": 0.85, "evidence": "Inferred from dosage form 'Suspension'"},
    "inj": {"route": "IV/IM", "confidence": 0.75, "evidence": "Inferred parenteral route from 'Inj.'"},
    "injection": {"route": "IV/IM", "confidence": 0.75, "evidence": "Inferred parenteral route from 'Injection'"},
    "drops": {"route": "Ophthalmic/Otological", "confidence": 0.80, "evidence": "Inferred from 'Drops'"},
    "cream": {"route": "Topical", "confidence": 0.90, "evidence": "Inferred from 'Cream'"},
    "ointment": {"route": "Topical", "confidence": 0.90, "evidence": "Inferred from 'Ointment'"},
    "gel": {"route": "Topical", "confidence": 0.90, "evidence": "Inferred from 'Gel'"}
}

EXPLICIT_ROUTE_PATTERN = re.compile(r'\b(?:IV|IM|PO|ORAL|SC|SL|TOPICAL|IVF|INHALATION)\b', re.IGNORECASE)

def build_field_provenance(value, confidence, source, evidence, status):
    """
    Builds auditable field-level provenance dictionary.
    """
    return {
        "value": value if value else "Not detected",
        "confidence": round(float(confidence), 4),
        "source": source,
        "evidence": evidence,
        "status": status
    }

def infer_medical_route_context(explicit_route, dosage_form, ocr_line_text):
    """
    Resolves route with explicit vs dosage-form contextual provenance.
    """
    # 1. Check explicit route in OCR text
    if explicit_route and explicit_route != "Not detected":
        return build_field_provenance(
            value=explicit_route,
            confidence=0.95,
            source="EXPLICIT_OCR",
            evidence=f"Explicit token '{explicit_route}' in handwriting",
            status="CONFIDENT"
        )

    m_exp = EXPLICIT_ROUTE_PATTERN.search(ocr_line_text)
    if m_exp:
        return build_field_provenance(
            value=m_exp.group(0).upper(),
            confidence=0.92,
            source="EXPLICIT_OCR",
            evidence=f"Explicit token '{m_exp.group(0)}' matched in line text",
            status="CONFIDENT"
        )

    # 2. Check dosage form contextual clue
    if dosage_form and isinstance(dosage_form, str):
        df_clean = dosage_form.lower().strip().replace(".", "")
        if df_clean in DOSAGE_FORM_ROUTE_MAP:
            info = DOSAGE_FORM_ROUTE_MAP[df_clean]
            return build_field_provenance(
                value=info["route"],
                confidence=info["confidence"],
                source="DOSAGE_FORM_CONTEXT",
                evidence=info["evidence"],
                status="INFERRED"
            )

    # 3. Check for dosage form words in full OCR line
    for df_key, info in DOSAGE_FORM_ROUTE_MAP.items():
        if re.search(r'\b' + df_key + r'(?:\.|\b)', ocr_line_text, re.IGNORECASE):
            return build_field_provenance(
                value=info["route"],
                confidence=info["confidence"],
                source="DOSAGE_FORM_CONTEXT",
                evidence=info["evidence"],
                status="INFERRED"
            )

    return build_field_provenance(
        value="Not detected",
        confidence=0.0,
        source="NOT_AVAILABLE",
        evidence="No explicit or contextual route evidence present",
        status="NOT_AVAILABLE"
    )

def resolve_field_provenance_record(field_name, field_value, ocr_text, trocr_evidence, paddle_evidence, db_evidence, conf=0.90):
    """
    Generates structured provenance record for any prescription field.
    """
    if not field_value or field_value == "Not detected":
        return build_field_provenance("Not detected", 0.0, "NOT_AVAILABLE", "No evidence detected", "NOT_AVAILABLE")

    if trocr_evidence and paddle_evidence and trocr_evidence.strip().lower() == paddle_evidence.strip().lower():
        source = "OCR_CONSENSUS"
        evidence = f"Agreement between TrOCR ({trocr_evidence}) and PaddleOCR ({paddle_evidence})"
        status = "CONFIDENT"
    elif db_evidence:
        source = "DATABASE"
        evidence = f"Database match against {db_evidence}"
        status = "CONFIDENT"
    elif trocr_evidence:
        source = "TROCR"
        evidence = f"TrOCR recognition: {trocr_evidence}"
        status = "CONFIDENT" if conf >= 0.80 else "INFERRED"
    else:
        source = "EXPLICIT_OCR"
        evidence = f"Raw text evidence: {ocr_text}"
        status = "CONFIDENT" if conf >= 0.80 else "INFERRED"

    return build_field_provenance(field_value, conf, source, evidence, status)
