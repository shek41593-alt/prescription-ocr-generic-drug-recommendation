import os
import csv
import difflib

class MedicineRetriever:
    def __init__(self, ground_truth_csv=r"E:\Trocr\data\ground_truth\ground_truth.csv"):
        self.csv_path = ground_truth_csv
        self.database = []
        self._load_database()

    def _load_database(self):
        if os.path.exists(self.csv_path):
            try:
                with open(self.csv_path, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        raw_t = row.get("raw_transcription", "").strip()
                        norm_t = row.get("normalized_transcription", "").strip()
                        if raw_t:
                            self.database.append({
                                "raw_name": raw_t,
                                "norm_name": norm_t if norm_t else raw_t.lower()
                            })
            except Exception:
                pass

    def match(self, candidate_text):
        if not candidate_text or not self.database:
            return {
                "medicine_text": candidate_text,
                "matched_brand": None,
                "generic_name": None,
                "composition": None,
                "strength": None,
                "confidence": None,
                "provenance": "UNKNOWN",
                "validation_status": "NO_DATABASE_MATCH"
            }

        norm_query = candidate_text.strip().lower()
        db_names = [item["norm_name"] for item in self.database]
        
        matches = difflib.get_close_matches(norm_query, db_names, n=1, cutoff=0.6)
        
        if matches:
            best_match = matches[0]
            # Find record
            rec = next((item for item in self.database if item["norm_name"] == best_match), None)
            ratio = difflib.SequenceMatcher(None, norm_query, best_match).ratio()
            
            return {
                "medicine_text": candidate_text,
                "matched_brand": rec["raw_name"] if rec else best_match,
                "generic_name": None, # Non-fabricated
                "composition": None,  # Non-fabricated
                "strength": None,     # Non-fabricated
                "confidence": float(round(ratio, 3)),
                "provenance": "RECOVERED",
                "validation_status": "MATCHED_WITH_CONFIDENCE" if ratio > 0.8 else "HUMAN_REVIEW_REQUIRED"
            }
        else:
            return {
                "medicine_text": candidate_text,
                "matched_brand": None,
                "generic_name": None,
                "composition": None,
                "strength": None,
                "confidence": None,
                "provenance": "UNKNOWN",
                "validation_status": "UNKNOWN"
            }
