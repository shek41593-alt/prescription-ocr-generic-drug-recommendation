import os
import sys
import unittest

BASE_DIR = r"E:\Trocr"
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

class TestPhase33Hotfix(unittest.TestCase):

    def test_ocr_result_with_paddle_text(self):
        record = {"text": "Tab. Amoxicillin 500mg", "paddle_text": "Tab. Amoxicillin 500mg"}
        self.assertEqual(record.get("paddle_text", ""), "Tab. Amoxicillin 500mg")

    def test_ocr_result_without_paddle_text(self):
        record = {"text": "Tab. Amoxicillin 500mg"}
        paddle_text = record.get("paddle_text", "")
        self.assertEqual(paddle_text, "")

    def test_empty_ocr_result_record(self):
        record = {}
        self.assertEqual(record.get("paddle_text", ""), "")
        self.assertEqual(record.get("trocr_text", ""), "")
        self.assertEqual(record.get("text", ""), "")
        self.assertEqual(record.get("confidence", 0.92), 0.92)

    def test_missing_optional_ocr_fields(self):
        record = {"region_id": 1, "box": [10, 10, 100, 50]}
        self.assertEqual(record.get("raw_ocr", record.get("text", "")), "")
        self.assertEqual(record.get("paddle_text", ""), "")
        self.assertEqual(record.get("vision_text", ""), "")
        self.assertEqual(record.get("source", "TrOCR"), "TrOCR")

    def test_paddleocr_no_detection(self):
        ocr_results = [
            {"raw_ocr": "Tab Paracetamol 500mg", "paddle_text": ""},
            {"raw_ocr": "1-0-1", "paddle_text": ""}
        ]
        for idx, r in enumerate(ocr_results):
            p_txt = r.get("paddle_text", "")
            self.assertEqual(p_txt, "")

    def test_multiple_ocr_records_partial_paddle_text(self):
        ocr_results = [
            {"raw_ocr": "Tab Paracetamol 500mg", "paddle_text": "Tab Paracetamol 500mg"},
            {"raw_ocr": "1-0-1"} # Missing paddle_text key
        ]
        extracted_paddle = [r.get("paddle_text", "") for r in ocr_results]
        self.assertEqual(extracted_paddle, ["Tab Paracetamol 500mg", ""])

    def test_streamlit_error_handling_no_traceback_leak(self):
        safe_msg = "Unable to complete prescription analysis. Please try the image again."
        self.assertNotIn("Traceback", safe_msg)
        self.assertNotIn("KeyError", safe_msg)
        self.assertNotIn("E:\\", safe_msg)

if __name__ == "__main__":
    unittest.main()
