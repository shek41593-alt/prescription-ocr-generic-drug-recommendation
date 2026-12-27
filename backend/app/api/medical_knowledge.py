"""
Phase 61B Medical Knowledge API Endpoints
Provides search and lookup routes for medical abbreviations, drug terminology,
clinical concepts, and scan-level evidence.
"""
from typing import Dict, Any, List, Optional
from fastapi import APIRouter, Query, HTTPException
from pydantic import BaseModel, Field

from backend.app.db.sqlite_db import db
from backend.app.services.knowledge_evidence_service import knowledge_evidence_service
from backend.app.services.external_terminology import rxnorm_client, openfda_client

router = APIRouter(prefix="/api/v1/medical-knowledge", tags=["Medical Knowledge"])


class AbbreviationResponse(BaseModel):
    id: Optional[int] = None
    abbreviation: str
    possible_expansions: List[str]
    domain_context: str
    language_regional_context: Optional[str] = None
    source: str
    review_status: str
    is_ambiguous: bool


class DrugTerminologyResponse(BaseModel):
    id: Optional[int] = None
    generic_name: str
    brand_aliases: List[str]
    spelling_variants: List[str]
    strength: Optional[str] = None
    dosage_form: Optional[str] = None
    route: Optional[str] = None
    external_id: Optional[str] = None
    source: str


class ClinicalConceptResponse(BaseModel):
    id: Optional[int] = None
    concept_term: str
    synonyms: List[str]
    abbreviations: Optional[List[str]] = None
    standard_id: Optional[str] = None
    source: str
    review_status: str


@router.get("/abbreviations/search", response_model=List[AbbreviationResponse])
def search_abbreviations(q: str = Query("", description="Abbreviation or keyword search query")):
    """Search medical abbreviations and short-form expansions."""
    return db.search_abbreviations(q)


@router.get("/drugs/search", response_model=List[DrugTerminologyResponse])
def search_drugs(q: str = Query("", description="Generic drug name, brand alias, or spelling variant")):
    """Search drug terminology, brand aliases, and ingredient mappings."""
    return db.search_drugs(q)


@router.get("/concepts/search", response_model=List[ClinicalConceptResponse])
def search_concepts(q: str = Query("", description="Clinical condition or symptom concept")):
    """Search standardized clinical concepts, synonyms, and SNOMED/ICD identifiers."""
    return db.search_concepts(q)


@router.get("/rxnorm/lookup")
def rxnorm_lookup(term: str = Query(..., description="Drug name for RxNorm query")):
    """Server-side RxNorm drug terminology lookup adapter."""
    return rxnorm_client.lookup_drug(term)


@router.get("/openfda/lookup")
def openfda_lookup(brand_name: str = Query(..., description="Brand name for openFDA label query")):
    """Server-side openFDA drug labeling lookup adapter."""
    return openfda_client.lookup_label(brand_name)


@router.get("/prescriptions/{scan_id}/knowledge-evidence")
def get_scan_knowledge_evidence(scan_id: str):
    """Retrieve line-grouped medical knowledge and external API evidence for a scan record."""
    record = db.get_prescription(scan_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Prescription scan ID '{scan_id}' not found.")
    return knowledge_evidence_service.get_scan_knowledge_evidence(record)
