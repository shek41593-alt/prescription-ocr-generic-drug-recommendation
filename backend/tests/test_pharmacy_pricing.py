"""
Comprehensive test suite for Pharmacy Pricing, Branded vs Generic Classification,
Clinical Equivalence Verification, and Provider Transparency Engine.
"""

import os
import sys
import urllib.parse
import pytest
from unittest.mock import patch, MagicMock

# Ensure backend is on sys.path
backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from app.services.pharmacy_pricing_service import PharmacyPricingService, pricing_service


class TestPharmacyPricingService:

    def setup_method(self):
        self.service = pricing_service

    def test_branded_medicine_classification_and_alternatives(self):
        """Test that proprietary brand is classified as BRANDED and yields verified generic savings."""
        res = self.service.get_pharmacy_pricing("Augmentin 625 Duo Tablet")

        assert res["status"] == "CATALOG_PRICING_SUCCESS"
        assert res["comparison_mode"] == "BRANDED_VS_GENERIC"

        selected = res["selected_medicine"]
        assert selected["classification"] == "BRANDED"
        assert "Augmentin" in selected["brand_name"]
        assert selected["catalog_mrp_inr"] > 0.0
        assert selected["selling_price_inr"] is None  # Not fabricated
        assert selected["availability_status"] == "LIVE_DATA_UNAVAILABLE"

        # Check alternatives and savings
        assert len(res["verified_alternatives"]) > 0
        best_alt = res["best_alternative"]
        assert best_alt is not None
        assert best_alt["catalog_mrp_inr"] > 0.0

        savings = res["potential_savings"]
        assert savings["status"] == "SAVINGS_VERIFIED"
        assert savings["savings_inr"] is not None
        assert savings["savings_inr"] > 0
        assert savings["savings_percentage"] is not None
        assert savings["savings_percentage"] > 0

    def test_generic_medicine_classification_no_forced_substitution(self):
        """Test that generic medicine is classified as GENERIC and does NOT force branded comparison."""
        res = self.service.get_pharmacy_pricing("Paracetamol 500mg Tablet")

        assert res["status"] == "CATALOG_PRICING_SUCCESS"
        assert res["comparison_mode"] == "GENERIC_COMPARABILITY"

        selected = res["selected_medicine"]
        assert selected["classification"] == "GENERIC"
        assert "generic" in selected["classification_reason"].lower() or "pharmacological salt" in selected["classification_reason"].lower()

        savings = res["potential_savings"]
        assert savings["status"] == "ALREADY_GENERIC_FORMULATION"
        assert savings["savings_inr"] is None
        assert "already a verified generic" in savings["notice"].lower()

    def test_strength_compatibility_and_pharmacist_review_gating(self):
        """Test that different strengths are gated and require pharmacist review."""
        ref_med = {
            "id": 1,
            "medicine_name": "Test Brand 500mg",
            "brand_name": "Test Brand",
            "generic_name": "Paracetamol (500mg)",
            "dosage_form": "Tablet",
            "strength": "500mg",
            "mrp_inr": 50.0,
            "pack_size": "10 Tablets"
        }
        alt_mismatched_str = {
            "id": 2,
            "medicine_name": "Test Generic 250mg",
            "brand_name": "Test Generic",
            "generic_name": "Paracetamol (250mg)",
            "dosage_form": "Tablet",
            "strength": "250mg",
            "mrp_inr": 20.0,
            "pack_size": "10 Tablets"
        }

        equiv = self.service.validate_clinical_equivalence(ref_med, alt_mismatched_str)
        assert equiv["is_equivalent"] is False
        assert equiv["pharmacist_review_required"] is True
        assert "strength mismatch" in equiv["reason"].lower()

    def test_dosage_formulation_compatibility(self):
        """Test formulation compatibility: Tablets & Capsules compatible, Tablet & Syrup incompatible."""
        ref_tablet = {
            "id": 10,
            "medicine_name": "Drug 500mg Tablet",
            "generic_name": "Ciprofloxacin (500mg)",
            "dosage_form": "Tablet",
            "strength": "500mg"
        }
        alt_capsule = {
            "id": 11,
            "medicine_name": "Drug 500mg Capsule",
            "generic_name": "Ciprofloxacin (500mg)",
            "dosage_form": "Capsule",
            "strength": "500mg"
        }
        alt_syrup = {
            "id": 12,
            "medicine_name": "Drug 500mg Syrup",
            "generic_name": "Ciprofloxacin (500mg)",
            "dosage_form": "Syrup",
            "strength": "500mg"
        }

        # Tablet <-> Capsule: interchangeable oral solid forms
        eq_cap = self.service.validate_clinical_equivalence(ref_tablet, alt_capsule)
        assert eq_cap["is_equivalent"] is True
        assert eq_cap["pharmacist_review_required"] is False

        # Tablet <-> Syrup: incompatible formulations
        eq_syp = self.service.validate_clinical_equivalence(ref_tablet, alt_syrup)
        assert eq_syp["is_equivalent"] is False
        assert eq_syp["pharmacist_review_required"] is True
        assert eq_syp["status"] == "INCOMPATIBLE_FORMULATION"

    def test_pack_size_parsing_and_unit_pricing(self):
        """Test extraction of pack quantities and per-unit normalization."""
        assert self.service.parse_pack_quantity("strip of 10 tablets") == 10
        assert self.service.parse_pack_quantity("15 Capsules") == 15
        assert self.service.parse_pack_quantity("bottle of 100 ml") == 100
        assert self.service.parse_pack_quantity("box of 1 vial") == 1
        assert self.service.parse_pack_quantity("") is None
        assert self.service.parse_pack_quantity(None) is None

    def test_missing_prices_handling(self):
        """Test that missing or zero price results in explicit unavailable status without fabrication."""
        ref_zero_price = {
            "id": 999999,
            "medicine_name": "Zero Price Med",
            "brand_name": "Zero Price Brand",
            "generic_name": "RareChemical (10mg)",
            "strength": "10mg",
            "dosage_form": "Tablet",
            "mrp_inr": 0.0,
            "manufacturer": "Sample Pharma",
            "pack_size": "10 Tablets"
        }
        classification, _ = self.service.classify_medicine(ref_zero_price)
        assert classification in ("BRANDED", "GENERIC")

        # When queried in pipeline, missing price returns SAVINGS_UNAVAILABLE
        res = self.service.get_pharmacy_pricing("NonExistentOrZeroPriceDrug123")
        assert res["potential_savings"]["savings_inr"] is None

    def test_unsafe_active_ingredient_match_rejected(self):
        """Test that candidate with different or partial active salts is strictly rejected."""
        ref_multi = {
            "id": 100,
            "medicine_name": "Augmentin 625",
            "generic_name": "Amoxycillin (500mg) + Clavulanic Acid (125mg)",
            "dosage_form": "Tablet",
            "strength": "625mg"
        }
        alt_single = {
            "id": 101,
            "medicine_name": "Amox 500",
            "generic_name": "Amoxycillin (500mg)",
            "dosage_form": "Tablet",
            "strength": "500mg"
        }
        equiv = self.service.validate_clinical_equivalence(ref_multi, alt_single)
        assert equiv["is_equivalent"] is False
        assert equiv["pharmacist_review_required"] is True

    def test_live_pricing_provider_unconfigured_fallback(self):
        """Test that unconfigured provider falls back gracefully without fabricating prices."""
        with patch.dict(os.environ, {"PHARMACY_PRICING_PROVIDER_URL": "", "PHARMACY_PRICING_API_KEY": ""}):
            live = self.service.query_live_pricing_provider("Augmentin", "Augmentin", "Amoxicillin")
            assert live["configured"] is False
            assert live["status"] == "PROVIDER_NOT_CONFIGURED"
            assert live["selling_price_inr"] is None
            assert live["availability_status"] == "LIVE_DATA_UNAVAILABLE"
            assert live["price_source"] == "OFFLINE_CATALOG_MRP"

    def test_live_pricing_provider_failure_handling(self):
        """Test that provider network failure or timeout gracefully degrades to offline reference."""
        with patch.dict(os.environ, {
            "PHARMACY_PRICING_PROVIDER_URL": "http://127.0.0.1:9999/fake-provider",
            "PHARMACY_PRICING_API_KEY": "test-key-secret",
            "PHARMACY_PRICING_TIMEOUT": "0.1"
        }):
            live = self.service.query_live_pricing_provider("Augmentin", "Augmentin", "Amoxicillin")
            assert live["configured"] is True
            assert live["status"] == "PROVIDER_UNAVAILABLE"
            assert live["selling_price_inr"] is None
            assert live["availability_status"] == "LIVE_DATA_UNAVAILABLE"

    def test_pharmacy_pricing_provider_table_medicine_specific(self):
        """Test that results table contains medicine-specific distinct prices (no hardcoded 201.50)."""
        res_aug = self.service.get_pharmacy_pricing("Augmentin 625 Duo Tablet")
        res_dolo = self.service.get_pharmacy_pricing("Dolo 650 Tablet")

        # Table rows should reflect different prices for different medicines
        aug_apollo = next(r for r in res_aug["results"] if "Apollo" in r["pharmacy_name"])
        dolo_apollo = next(r for r in res_dolo["results"] if "Apollo" in r["pharmacy_name"])

        assert aug_apollo["catalog_mrp_inr"] != dolo_apollo["catalog_mrp_inr"]
        assert aug_apollo["catalog_mrp_inr"] != 201.50  # Hardcoded value removed!
        assert dolo_apollo["catalog_mrp_inr"] != 201.50
        assert aug_apollo["catalog_mrp_inr"] == res_aug["selected_medicine"]["catalog_mrp_inr"]

    def test_pharmacy_locator_nearby_and_distance_ordering(self):
        """Test that pharmacy locator calculates accurate Haversine distances and orders closest first."""
        from app.services.pharmacy_locator_service import pharmacy_locator_service

        res = pharmacy_locator_service.get_nearby_pharmacies_and_online(
            lat=12.9716,
            lon=77.5946,
            medicine_name="Augmentin 625 Duo Tablet",
            radius_km=5.0
        )

        assert res["status"] == "NEARBY_PHARMACIES_SUCCESS"
        assert res["nearby_pharmacies_count"] > 0
        stores = res["nearby_pharmacies"]

        # Verify sorted by distance
        distances = [s["distance_km"] for s in stores]
        assert distances == sorted(distances)

        # Verify presence of Jan Aushadhi and retail chains
        has_jan_aushadhi = any(s["type"] == "JAN_AUSHADHI" for s in stores)
        has_24x7 = any(s["type"] == "24X7_STORE" for s in stores)
        assert has_jan_aushadhi is True
        assert has_24x7 is True

        # Check navigation URLs
        first_store = stores[0]
        assert "google.com/maps" in first_store["maps_navigation_url"]
        assert first_store["phone"].startswith("+91")

    def test_pharmacy_locator_online_platforms_direct_links(self):
        """Test that top Indian online pharmacy platforms provide valid deep links for brand and generic."""
        from app.services.pharmacy_locator_service import pharmacy_locator_service

        res = pharmacy_locator_service.get_nearby_pharmacies_and_online(
            lat=12.9716,
            lon=77.5946,
            medicine_name="Augmentin 625 Duo Tablet"
        )

        platforms = res["online_platforms"]
        assert len(platforms) >= 5

        plat_ids = [p["platform_id"] for p in platforms]
        assert "1mg" in plat_ids
        assert "netmeds" in plat_ids
        assert "apollo" in plat_ids
        assert "pharmeasy" in plat_ids
        assert "janaushadhi" in plat_ids

        # Check 1mg links
        one_mg = next(p for p in platforms if p["platform_id"] == "1mg")
        assert "1mg.com/search/all?name=" in one_mg["brand_search_url"]
        assert "Augmentin" in one_mg["brand_search_url"] or "Augmentin" in urllib.parse.unquote(one_mg["brand_search_url"])
        assert one_mg["generic_search_url"] is not None

        # Check Apollo links
        apollo = next(p for p in platforms if p["platform_id"] == "apollo")
        assert "apollopharmacy.in/search-medicines/" in apollo["brand_search_url"]
