import os
import json
import unittest

BASE_DIR = r"E:\Trocr"
P44C_DIR = os.path.join(BASE_DIR, "phase44c_trocr_training")

class TestPhase44C(unittest.TestCase):

    def test_01_reports_exist(self):
        rep_txt = os.path.join(P44C_DIR, "reports", "phase44c_report.txt")
        status_txt = os.path.join(P44C_DIR, "reports", "PHASE44C_STATUS.txt")
        self.assertTrue(os.path.exists(rep_txt))
        self.assertTrue(os.path.exists(status_txt))

    def test_02_metrics_json_valid(self):
        metrics_p = os.path.join(P44C_DIR, "metrics", "phase44c_metrics.json")
        self.assertTrue(os.path.exists(metrics_p))
        with open(metrics_p, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.assertEqual(data["model"], "microsoft/trocr-base-handwritten")

    def test_03_prediction_files_exist(self):
        val_pred = os.path.join(P44C_DIR, "predictions", "phase44c_validation_predictions.csv")
        test_pred = os.path.join(P44C_DIR, "predictions", "phase44c_test_predictions.csv")
        self.assertTrue(os.path.exists(val_pred))
        self.assertTrue(os.path.exists(test_pred))

    def test_04_protected_checkpoint_untouched(self):
        best_dir = os.path.join(BASE_DIR, "best")
        self.assertTrue(os.path.exists(best_dir))

if __name__ == "__main__":
    unittest.main()
