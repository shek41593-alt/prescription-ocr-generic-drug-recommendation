"""
Phase 61B Clinical Knowledge & Evidence Retrieval Service
Gathers medical knowledge, drug terminology mappings, RxNorm/openFDA evidence,
and clinical concepts for prescription lines and scan records.
"""
import time
from typing import Dict, Any, List
from backend.app.db.sqlite_db import db
from backend.app.services.abbreviation_resolver import abbreviation_resolver
from backend.app.services.external_terminology import rxnorm_client, openfda_client


class KnowledgeEvidenceService:
    """Consolidates evidence from local tables, RxNorm API, and openFDA API."""

    def analyze_line_abbreviations(self, raw_ocr_line: str) -> Dict[str, Any]:
        return abbreviation_resolver.resolve_line_abbreviations(raw_ocr_line)

    def get_line_knowledge_evidence(self, raw_ocr_line: str, brand_hint: str = "") -> Dict[str, Any]:
        if not raw_ocr_line or not raw_ocr_line.strip():
            return {
                "raw_ocr_text": raw_ocr_line,
                "abbreviation_analysis": abbreviation_resolver.resolve_line_abbreviations(""),
                "drug_terminology": None,
                "rxnorm_evidence": None,
                "openfda_evidence": None,
                "clinical_concepts": []
            }

        # 1. Resolve abbreviations
        abbr_res = abbreviation_resolver.resolve_line_abbreviations(raw_ocr_line)

        # 2. Query local drug terminology
        search_term = brand_hint or raw_ocr_line
        local_drugs = db.search_drugs(search_term)
        drug_term = local_drugs[0] if local_drugs else None

        # Determine target brand/generic name for external search
        target_name = brand_hint or (drug_term["generic_name"] if drug_term else raw_ocr_line)

        # 3. External RxNorm Lookup
        rxnorm_res = rxnorm_client.lookup_drug(target_name)

        # 4. External openFDA Lookup
        openfda_res = openfda_client.lookup_label(brand_hint or target_name)

        # 5. Local Clinical Concepts Search
        concepts = db.search_concepts(search_term)

        return {
            "query_term": search_term,
            "raw_ocr_text": raw_ocr_line,
            "abbreviation_analysis": abbr_res,
            "drug_terminology": drug_term,
            "rxnorm_evidence": rxnorm_res,
            "openfda_evidence": openfda_res,
            "clinical_concepts": concepts,
            "retrieval_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "disclaimer": "Clinical terminology and drug-label evidence are for pharmacist decision support only and do not constitute automated prescribing advice."
        }

    def get_scan_knowledge_evidence(self, scan_record: Dict[str, Any]) -> Dict[str, Any]:
        scan_id = scan_record.get("scan_id", "unknown")
        meds = scan_record.get("medicines") or scan_record.get("medications") or scan_record.get("needs_verification") or []

        line_evidences = []
        for m in meds:
            raw_text = m.get("raw_ocr_text") or m.get("raw_ocr") or m.get("medicine_name") or ""
            brand = m.get("brand_match") or m.get("medicine_name") or ""
            ev = self.get_line_knowledge_evidence(raw_text, brand_hint=brand)
            ev["line_id"] = m.get("line_id", "line_unknown")
            line_evidences.append(ev)

        return {
            "scan_id": scan_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "total_lines_analyzed": len(line_evidences),
            "line_evidences": line_evidences,
            "safety_disclaimer": "Medical knowledge evidence is for authorized reviewer decision support only."
        }


knowledge_evidence_service = KnowledgeEvidenceService()
