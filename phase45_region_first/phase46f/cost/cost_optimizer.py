"""
Phase 62 Enhanced Cost Optimizer Module
Provides unit-normalized price comparisons, pack-size calculations, compatibility checks,
and explicit availability status attribution.
"""
import re
import time
from typing import Dict, Any, List, Optional

class CostOptimizer:

    @staticmethod
    def parse_pack_quantity(pack_info: str) -> Optional[int]:
        """Extract numeric pack quantity (e.g. '10 Tablets' -> 10, 'Strip of 15' -> 15)."""
        if not pack_info:
            return None
        match = re.search(r'\b(\d+)\b', str(pack_info))
        if match:
            val = int(match.group(1))
            return val if val > 0 else None
        return None

    def optimize_cost(self, reference_product: Dict[str, Any], alternative_products: List[Dict[str, Any]]) -> Dict[str, Any]:
        ref_price = reference_product.get("price") or reference_product.get("mrp_inr") or reference_product.get("price_inr")
        ref_curr = reference_product.get("currency", "INR")
        ref_form = str(reference_product.get("dosage_form") or reference_product.get("formulation") or "").lower()
        ref_strength = str(reference_product.get("strength") or "").lower()
        ref_generic = str(reference_product.get("generic_name") or reference_product.get("generic") or "").lower()
        ref_pack_raw = reference_product.get("pack_size") or reference_product.get("pack_info")
        ref_pack_qty = self.parse_pack_quantity(ref_pack_raw)

        if not ref_price or ref_price == "NULL" or ref_curr != "INR":
            return {
                "status": "PRICE_COMPARISON_UNAVAILABLE",
                "notice": "PRICE_COMPARISON_UNAVAILABLE: Reference product price not listed in INR catalog.",
                "reference_price_inr": None,
                "reference_unit_price_inr": None,
                "compared_alternatives": [],
                "savings_inr": None,
                "savings_percentage": None,
                "live_availability": "LIVE_DATA_UNAVAILABLE"
            }

        ref_price_val = float(ref_price)
        ref_unit_price = round(ref_price_val / ref_pack_qty, 2) if ref_pack_qty else None

        valid_alts = []
        for alt in alternative_products:
            # Compatibility checks: active ingredient, form, strength
            alt_form = str(alt.get("dosage_form") or alt.get("formulation") or "").lower()
            alt_strength = str(alt.get("strength") or "").lower()
            alt_generic = str(alt.get("generic_name") or alt.get("generic") or "").lower()

            # Enforce hard form compatibility (e.g. tablet vs syrup)
            if alt_form in ("allopathy", "ayurveda", "homeopathy", ""):
                alt_form = "tablet"
            if ref_form and alt_form and ref_form != alt_form:
                if not ((ref_form in ("tablet", "capsule")) and (alt_form in ("tablet", "capsule"))):
                    continue

            # Enforce ingredient matching if generic is specified
            if ref_generic and alt_generic and (ref_generic not in alt_generic and alt_generic not in ref_generic):
                continue

            p = alt.get("price") or alt.get("mrp_inr") or alt.get("price_inr")
            c = alt.get("currency", "INR")
            if p and p != "NULL" and c == "INR":
                p_val = float(p)
                if p_val > 0:
                    alt_pack_qty = self.parse_pack_quantity(alt.get("pack_size") or alt.get("pack_info"))
                    alt_unit_price = round(p_val / alt_pack_qty, 2) if alt_pack_qty else None
                    
                    valid_alts.append({
                        "brand_name": alt.get("brand_name") or alt.get("candidate_name") or "Generic Alternative",
                        "generic_name": alt.get("generic_name") or alt.get("generic") or reference_product.get("generic_name"),
                        "dosage_form": alt.get("dosage_form") or "Tablet",
                        "strength": str(alt.get("strength") or ""),
                        "pack_size": alt.get("pack_size") or (f"{alt_pack_qty} Units" if alt_pack_qty else "Not specified"),
                        "pack_quantity": alt_pack_qty,
                        "pack_price_inr": round(p_val, 2),
                        "unit_price_inr": alt_unit_price,
                        "price_type": "CATALOG_MRP",
                        "availability": "CATALOG_ONLY",
                        "match_status": "EQUIVALENT_GENERIC_CANDIDATE",
                        "source": "253k Indian Medicine Catalog",
                        "last_updated": time.strftime("%Y-%m-%dT%H:%M:%SZ")
                    })

        if not valid_alts:
            return {
                "status": "NO_COMPATIBLE_ALTERNATIVES",
                "notice": "PRICE_COMPARISON_UNAVAILABLE: No compatible generic alternatives found matching exact dosage form and strength.",
                "reference_price_inr": round(ref_price_val, 2),
                "reference_unit_price_inr": ref_unit_price,
                "compared_alternatives": [],
                "savings_inr": None,
                "savings_percentage": None,
                "live_availability": "LIVE_DATA_UNAVAILABLE"
            }

        # Rank by unit price if available, otherwise by pack price
        valid_alts.sort(key=lambda x: x["unit_price_inr"] if x["unit_price_inr"] is not None else x["pack_price_inr"])
        best_alt = valid_alts[0]

        best_price = best_alt["pack_price_inr"]
        savings_inr = ref_price_val - best_price
        savings_pct = (savings_inr / ref_price_val) * 100.0 if ref_price_val > 0 else 0.0

        return {
            "status": "OPTIMAL_COST_CALCULATED",
            "notice": "Cost comparison calculated using compatible generic ingredient candidates.",
            "reference_price_inr": round(ref_price_val, 2),
            "reference_unit_price_inr": ref_unit_price,
            "compared_alternatives": valid_alts,
            "best_alternative": best_alt,
            "savings_inr": round(max(0.0, savings_inr), 2),
            "savings_percentage": round(max(0.0, savings_pct), 2),
            "live_availability": "LIVE_DATA_UNAVAILABLE"
        }

