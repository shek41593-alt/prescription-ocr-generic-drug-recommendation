"""
Phase 57/58 Persistent Data Store
Provides file-backed persistent storage for prescription scans, candidate matches,
safety gate decisions, and pharmacist review audit records.
"""
import os
import json
import time
import uuid
import threading
from typing import Dict, Any, List, Optional

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "persistence")
os.makedirs(DATA_DIR, exist_ok=True)
DB_FILE = os.path.join(DATA_DIR, "prescriptions_db.json")

_DB_LOCK = threading.Lock()

class PrescriptionDatabase:
    def __init__(self, db_path: str = DB_FILE):
        self.db_path = db_path
        self._ensure_file()

    def _ensure_file(self):
        with _DB_LOCK:
            if not os.path.exists(self.db_path):
                initial_data = {
                    "prescriptions": {},
                    "audit_logs": []
                }
                self._write_raw(initial_data)
                self._seed_default_cases()

    def _read_raw(self) -> Dict[str, Any]:
        try:
            with open(self.db_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"prescriptions": {}, "audit_logs": []}

    def _write_raw(self, data: Dict[str, Any]):
        tmp_path = self.db_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, self.db_path)

    def _seed_default_cases(self):
        # Production ready: no fake demo prescriptions pre-seeded.
        pass

    def save_prescription(self, scan_data: Dict[str, Any]):
        with _DB_LOCK:
            data = self._read_raw()
            scan_id = scan_data["scan_id"]
            data["prescriptions"][scan_id] = scan_data
            self._write_raw(data)

    def get_prescription(self, scan_id: str) -> Optional[Dict[str, Any]]:
        with _DB_LOCK:
            data = self._read_raw()
            return data["prescriptions"].get(scan_id)

    def list_prescriptions(self) -> List[Dict[str, Any]]:
        with _DB_LOCK:
            data = self._read_raw()
            return list(data["prescriptions"].values())

    def save_audit_record(self, record: Dict[str, Any]):
        with _DB_LOCK:
            data = self._read_raw()
            data["audit_logs"].append(record)
            
            # Also update status of corresponding prescription if reviewed
            scan_id = record.get("scan_id")
            if scan_id in data["prescriptions"]:
                p = data["prescriptions"][scan_id]
                p["status"] = "VERIFIED_BY_PHARMACIST" if record.get("action") in ["ACCEPT", "APPROVE", "CORRECT"] else "REJECTED_BY_PHARMACIST"
                p["reviewer_decision"] = record
            
            self._write_raw(data)

from .sqlite_db import SQLitePrescriptionDatabase as PrescriptionDatabase, db
