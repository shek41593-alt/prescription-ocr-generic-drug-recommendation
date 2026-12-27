"""
FastAPI Pharmacy Router
Provides:
- Dynamic, catalog-aware medicine pricing and verified savings.
- Geolocation-based physical medical store navigation (Jan Aushadhi, Apollo, MedPlus).
- Direct deep links to top Indian e-pharmacy platforms (Tata 1mg, Netmeds, Apollo 24/7, PharmEasy).
"""

from typing import Optional
from fastapi import APIRouter, Query
try:
    from backend.app.services.pharmacy_pricing_service import pricing_service
    from backend.app.services.pharmacy_locator_service import pharmacy_locator_service
except ImportError:
    from app.services.pharmacy_pricing_service import pricing_service
    from app.services.pharmacy_locator_service import pharmacy_locator_service

router = APIRouter()

@router.get("/prices")
def get_pharmacy_prices(medicine_name: Optional[str] = Query(None)):
    """
    Returns dynamic, medicine-specific pricing in INR, classified as branded or generic,
    with verified generic alternatives, clinical equivalence gating, and provider attribution.
    """
    return pricing_service.get_pharmacy_pricing(medicine_name)

@router.get("/nearby")
def get_nearby_pharmacies(
    lat: Optional[float] = Query(None, description="User latitude (GPS)"),
    lon: Optional[float] = Query(None, description="User longitude (GPS)"),
    medicine_name: Optional[str] = Query(None, description="Prescribed medicine name"),
    radius_km: float = Query(5.0, description="Search radius in kilometers")
):
    """
    Returns nearby physical medical stores relative to user geolocation with Google Maps directions,
    phone numbers, opening hours, and direct links to online pharmacy platforms.
    """
    return pharmacy_locator_service.get_nearby_pharmacies_and_online(
        lat=lat,
        lon=lon,
        medicine_name=medicine_name,
        radius_km=radius_km
    )
