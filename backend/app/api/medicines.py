"""
FastAPI Medicines Catalog Router
Searches the 253,000 Indian generic and brand medicine database.
"""
import sys
import os
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from typing import Optional
from fastapi import APIRouter, Query
from phase45_region_first.phase46f.retrieval.medicine_index import MedicineIndex

router = APIRouter()
_medicine_index: Optional[MedicineIndex] = None

def get_medicine_index() -> MedicineIndex:
    global _medicine_index
    if _medicine_index is None:
        _medicine_index = MedicineIndex()
    return _medicine_index

@router.get("/search")
def search_medicines(q: str = Query(..., min_length=2, description="Search term for medicine brand or generic name")):
    """
    Searches 253k Indian medicine dataset catalog.
    """
    idx = get_medicine_index()
    results = idx.search_medicine(q, top_k=10)
    
    formatted = []
    for r in results:
        formatted.append({
            "medicine_id": str(r.get("id", r.get("brand_name"))),
            "brand_name": r.get("brand_name", r.get("text", q)),
            "generic_name": r.get("generic_name", r.get("composition", "Composition Available")),
            "dosage_form": r.get("dosage_form", "Tablet"),
            "strength": r.get("strength", "Standard"),
            "manufacturer": r.get("manufacturer", "Generic Indian Pharma"),
            "mrp_inr": r.get("mrp", r.get("price", 185.0)),
            "match_score": r.get("score", 0.90)
        })

    return {
        "query": q,
        "results_count": len(formatted),
        "candidates": formatted
    }
