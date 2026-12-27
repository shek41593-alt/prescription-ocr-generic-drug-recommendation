"""
Phase 61B Unit and Integration Test Suite
Verifies medical abbreviation resolution, drug terminology lookup,
RxNorm/openFDA external adapters, SQLite schema initialization, and FastAPI endpoints.
"""
import unittest
import json
import os
import sys

# Ensure project root is on sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from unittest.mock import patch, MagicMock
from backend.app.db.sqlite_db import db
from backend.app.services.abbreviation_resolver import abbreviation_resolver
from backend.app.services.external_terminology import rxnorm_client, openfda_client
from backend.app.services.knowledge_evidence_service import knowledge_evidence_service
from backend.app.api.medical_knowledge import router as medical_knowledge_router
from fastapi import FastAPI
from fastapi.testclient import TestClient

# Create lightweight test app
test_app = FastAPI()
test_app.include_router(medical_knowledge_router)


import tempfile

class TestPhase61BMedicalKnowledge(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.db_file = os.path.join(cls.temp_dir.name, "test_med_kb.db")
        cls.test_db = db
        cls.test_db.db_path = cls.db_file
        cls.test_db._init_db()
        cls.test_db._seed_medical_knowledge_if_empty()

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def setUp(self):
        self.client = TestClient(test_app)

    def test_database_seeding(self):
        abbrs = db.search_abbreviations("BD")
        self.assertGreater(len(abbrs), 0)
        self.assertEqual(abbrs[0]["abbreviation"], "BD")
        self.assertIn("Bis in die (Twice daily)", abbrs[0]["possible_expansions"])

        drugs = db.search_drugs("Augmentin")
        self.assertGreater(len(drugs), 0)
        self.assertIn("Augmentin", drugs[0]["brand_aliases"])

        concepts = db.search_concepts("Hypertension")
        self.assertGreater(len(concepts), 0)
        self.assertEqual(concepts[0]["concept_term"], "Essential Hypertension")

    def test_abbreviation_resolver_unambiguous(self):
        res = abbreviation_resolver.resolve_line_abbreviations("Tab Augmentin 625mg BD PC")
        self.assertEqual(res["status"], "UNAMBIGUOUS_EXPANSION_SUGGESTION")
        self.assertFalse(res["has_ambiguity"])

        tokens = [d["token"].upper() for d in res["detected_abbreviations"]]
        self.assertIn("TAB", tokens)
        self.assertIn("BD", tokens)
        self.assertIn("PC", tokens)

        # Confirm original OCR text was NOT overwritten
        self.assertEqual(res["raw_text"], "Tab Augmentin 625mg BD PC")

    def test_abbreviation_resolver_ambiguous(self):
        # OD is flagged as ambiguous (Once daily vs Oculus Dexter)
        res = abbreviation_resolver.resolve_line_abbreviations("Tab Paracetamol 650mg OD")
        self.assertEqual(res["status"], "AMBIGUOUS_EXPANSION_SUGGESTION")
        self.assertTrue(res["has_ambiguity"])
        self.assertIn("OD", [d["token"].upper() for d in res["detected_abbreviations"]])

    @patch("urllib.request.urlopen")
    def test_external_adapters_fallback(self, mock_urlopen):
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps({"idGroup": {"rxnormId": ["161"]}}).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        rx_res = rxnorm_client.lookup_drug("Paracetamol")
        self.assertIn(rx_res["status"], ["SUCCESS", "NOT_FOUND", "UNAVAILABLE"])
        self.assertIn("source", rx_res)

        fda_res = openfda_client.lookup_label("Augmentin")
        self.assertIn(fda_res["status"], ["SUCCESS", "NOT_FOUND", "UNAVAILABLE"])
        self.assertIn("source", fda_res)

    @patch("urllib.request.urlopen")
    def test_knowledge_evidence_service(self, mock_urlopen):
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps({"idGroup": {"rxnormId": ["161"]}}).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp
        mock_urlopen.return_value = mock_resp

        ev = knowledge_evidence_service.get_line_knowledge_evidence("Tab Augmentin 625mg BD", brand_hint="Augmentin")
        self.assertIsNotNone(ev["abbreviation_analysis"])
        self.assertIsNotNone(ev["drug_terminology"])
        self.assertIn("disclaimer", ev)

    def test_fastapi_endpoints(self):
        # Abbreviations search endpoint
        resp1 = self.client.get("/api/v1/medical-knowledge/abbreviations/search?q=SOS")
        self.assertEqual(resp1.status_code, 200)
        data1 = resp1.json()
        self.assertGreater(len(data1), 0)
        self.assertEqual(data1[0]["abbreviation"], "SOS")

        # Drug terminology endpoint
        resp2 = self.client.get("/api/v1/medical-knowledge/drugs/search?q=Paracetamol")
        self.assertEqual(resp2.status_code, 200)
        data2 = resp2.json()
        self.assertGreater(len(data2), 0)

        # Clinical concepts endpoint
        resp3 = self.client.get("/api/v1/medical-knowledge/concepts/search?q=Diabetes")
        self.assertEqual(resp3.status_code, 200)
        data3 = resp3.json()
        self.assertGreater(len(data3), 0)


if __name__ == "__main__":
    unittest.main()
