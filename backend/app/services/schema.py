"""
Pydantic Schemas for Clinical Prescription Document Parsing
Enforces strict document-level semantic zoning and structured JSON outputs.
"""
from typing import List, Optional, Any, Union, Dict
from pydantic import BaseModel, Field, ConfigDict


class Demographics(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: Optional[str] = Field(None, description="Patient full name")
    age: Optional[Union[int, str]] = Field(None, description="Patient age")
    gender: Optional[str] = Field(None, description="Male, Female, or Other")


class Complaint(BaseModel):
    model_config = ConfigDict(extra="ignore")
    symptom: str = Field(..., description="Chief complaint or reported symptom")
    duration: Optional[str] = Field(None, description="Duration e.g., 3 days, 1 week")
    notes: Optional[str] = Field(None, description="Additional symptom context")


class Vitals(BaseModel):
    model_config = ConfigDict(extra="ignore")
    blood_pressure: Optional[str] = Field(None, description="BP e.g., 150/90 mmHg")
    pulse: Optional[str] = Field(None, description="Pulse or heart rate")
    temperature: Optional[str] = Field(None, description="Body temperature")
    general_notes: Optional[str] = Field(None, description="Other O/E notes")


class PrescribedItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    raw_transcription: str = Field(..., description="Exact literal text from the Rx section")
    identified_brand: Optional[str] = Field(None, description="Commercial brand name if identified")
    identified_generic: Optional[str] = Field(None, description="Active ingredient if identifiable")
    dosage_form: Optional[str] = Field(None, description="Tablet, Capsule, Syrup, Drops, etc.")
    strength: Optional[str] = Field(None, description="Dosage strength e.g., 20mg, 500mg, 650mg")
    dosing_schedule: Optional[str] = Field(None, description="Notation like 1-0-0, 0-1-0, 1-0-1, BD, OD")
    timing_expanded: Optional[str] = Field(None, description="Human readable: e.g., Morning only")
    duration: Optional[str] = Field(None, description="Duration e.g., 30 days, 5 days")
    instructions: Optional[str] = Field(None, description="e.g., After food, empty stomach")
    clinical_purpose: Optional[str] = Field(None, description="Indication matching clinical symptoms")
    confidence: float = Field(default=1.0, description="OCR/Visual interpretation confidence (0.0 to 1.0)")


class ClinicalPrescriptionDocument(BaseModel):
    model_config = ConfigDict(extra="ignore")
    patient_info: Demographics = Field(default_factory=Demographics)
    complaints: List[Union[Complaint, Dict[str, Any], str]] = Field(default_factory=list)
    medical_history: List[Union[str, Dict[str, Any]]] = Field(default_factory=list)
    examination_vitals: Optional[Union[Vitals, Dict[str, Any]]] = Field(default_factory=Vitals)
    prescriptions: List[PrescribedItem] = Field(default_factory=list)
    follow_up_advice: Optional[Union[str, List[Any], Dict[str, Any]]] = Field(None)
    needs_manual_verification: bool = Field(default=False)
