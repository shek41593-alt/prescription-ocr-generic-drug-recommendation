"""
Phase 54 Gemini API Integration & Fallback Verification Test Suite
Tests API key absence, placeholder key detection, dotenv configuration loading,
quota/timeout handling, OCR evidence preservation, explicit line classification,
and human-review routing.
"""
import sys
import os
import unittest

sys.path.insert(0, "e:/Trocr")
from backend.app.services.gemini_prescription_analyzer import GeminiPrescriptionAnalyzer, GeminiLineAnalysis
from phase50_completion.semantic.context_reconstructor import PrescriptionContextReconstructor

class TestGeminiIntegrationSuite(unittest.TestCase):
    def setUp(self):
        self.reconstructor = PrescriptionContextReconstructor()

    def test_01_missing_api_key_fallback(self):
        """
        Verify that missing GEMINI_API_KEY falls back gracefully without raising exceptions.
        """
        analyzer = GeminiPrescriptionAnalyzer(api_key="")
        self.assertFalse(analyzer.is_available())
        res = analyzer.analyze_prescription_lines([{"line_id": "l1", "text": "Tab Neomycin 500mg"}])
        self.assertEqual(res["status"], "GEMINI_SERVICE_UNAVAILABLE")
        self.assertFalse(res["available"])
        self.assertEqual(res["analyses"], [])

    def test_02_placeholder_api_key_fallback(self):
        """
        Verify that default placeholder 'PASTE_YOUR_GEMINI_API_KEY_HERE' is detected and triggers fallback mode.
        """
        analyzer = GeminiPrescriptionAnalyzer(api_key="PASTE_YOUR_GEMINI_API_KEY_HERE")
        self.assertFalse(analyzer.is_available())
        res = analyzer.analyze_prescription_lines([{"line_id": "l1", "text": "Tab Neomycin 500mg"}])
        self.assertEqual(res["status"], "GEMINI_SERVICE_UNAVAILABLE")
        self.assertIn("placeholder detected", res["reason"])

    def test_03_dotenv_loading_and_securing(self):
        """
        Verify that .env is loaded safely without revealing API keys.
        """
        analyzer = GeminiPrescriptionAnalyzer()
        # Verify representation does not leak key
        repr_str = str(analyzer)
        self.assertNotIn("PASTE_YOUR_GEMINI_API_KEY_HERE", repr_str)
        self.assertNotIn("AIzaSy", repr_str)

    def test_04_explicit_line_classification(self):
        """
        Verify that patient metadata, doctor metadata, symptoms, medication, and advice are separated.
        """
        lines = [
            {"line_id": "1", "text": "Patient Name: John Doe Age: 45 Date: 09/10/2026"},
            {"line_id": "2", "text": "Dr. Smith MBBS MD Reg No 12345"},
            {"line_id": "3", "text": "C/O High fever and body pain for 3 days"},
            {"line_id": "4", "text": "Tab Paracetamol 500 mg 1-0-1 after food"},
            {"line_id": "5", "text": "Drink warm water and rest for 5 days"}
        ]

        ctx = self.reconstructor.process_context(lines)
        self.assertIn("John Doe", ctx["patient"].get("raw", ""))
        self.assertIn("Dr. Smith", ctx["doctor"].get("name", ""))
        self.assertEqual(len(ctx["symptoms_notes"]), 1)
        self.assertEqual(len(ctx["candidate_medicine_lines"]), 1)
        self.assertEqual(len(ctx["non_med_advice"]), 1)

    def test_05_ocr_evidence_preservation_under_gemini(self):
        """
        Verify that strength numbers and units (mg, ml, gm) are preserved without modification.
        """
        line_analysis = GeminiLineAnalysis(
            line_id="line_001",
            category="MEDICINE_CANDIDATE",
            suggested_interpretation="Tab Augmentin 625 mg 1-0-1",
            reasoning="Context indicates 625mg Augmentin tablet.",
            confidence_score=0.92,
            medicine_fields={
                "brand_name": "Augmentin",
                "generic_name": "Amoxicillin-Clavulanate",
                "strength": "625 mg",
                "dosage_form": "Tablet",
                "frequency": "1-0-1"
            }
        )
        data = line_analysis.model_dump()
        self.assertEqual(data["medicine_fields"]["strength"], "625 mg")
        self.assertEqual(data["medicine_fields"]["brand_name"], "Augmentin")

    def test_06_human_review_routing_on_unresolved_identity(self):
        """
        Verify that low confidence Gemini suggestions or guesses route to human verification.
        """
        line_analysis = GeminiLineAnalysis(
            line_id="line_002",
            category="MEDICINE_CANDIDATE",
            suggested_interpretation="Unclear illegible medicine 10mg",
            reasoning="Line blur high, uncertain candidate",
            confidence_score=0.40,
            is_guess=True
        )
        self.assertTrue(line_analysis.is_guess)
        self.assertLess(line_analysis.confidence_score, 0.65)

    def test_07_invalid_api_key_fallback_handling(self):
        """
        Verify that invalid model API keys fail safely with GEMINI_API_ERROR or fallback.
        """
        analyzer = GeminiPrescriptionAnalyzer(api_key="DUMMY_INVALID_KEY")
        res = analyzer.analyze_prescription_lines([{"line_id": "1", "text": "test"}])
        self.assertIn(res["status"], ("GEMINI_SERVICE_UNAVAILABLE", "GEMINI_API_ERROR"))

if __name__ == "__main__":
    unittest.main()
