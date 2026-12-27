from typing import List, Optional
from pydantic import BaseModel, Field

class MedicationItem(BaseModel):
    name: str = Field(description="Commercial/brand name as written under Rx (e.g., Omez, Amlo, Ondem)")
    generic_name: str = Field(description="Active pharmacological salt (e.g., Omeprazole, Amlodipine, Ondansetron)")
    dosage_form: str = Field(description="Tablet, Capsule, Syrup, Drops, Injection, etc.")
    strength: str = Field(description="Strength (e.g., 20mg, 5mg, 4mg)")
    schedule: str = Field(description="Dosing schedule expanded (e.g., 1-0-0: Morning only)")
    duration: str = Field(description="Course duration (e.g., 3 days, 30 days)")
    instructions: str = Field(description="Food relation e.g., Before Food (B/F), After Food (A/F)")
    purpose: str = Field(description="Clinical indication matching the patient's complaints")
    branded_price_est: float = Field(description="Estimated branded MRP in INR")
    generic_price_est: float = Field(description="Estimated Jan Aushadhi / generic equivalent in INR")
    savings_percentage: int = Field(description="Savings percentage choosing generic")

class PharmacyNavigation(BaseModel):
    pharmacy_name: str
    address: str
    distance_km: float
    maps_navigation_url: str

class PrescriptionResponse(BaseModel):
    patient_summary: str = Field(description="Format: Name, Age, Gender (e.g., Niveditha, 33y Female)")
    medications: List[MedicationItem]
    total_estimated_branded: float
    total_estimated_generic: float
    total_savings_inr: float
    nearby_pharmacy: PharmacyNavigation
    requires_human_review: bool
