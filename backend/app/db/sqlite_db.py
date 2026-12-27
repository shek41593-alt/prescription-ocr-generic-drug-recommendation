"""
Phase 60 Deployment Engineering: Production SQLite Database Module
Provides an ACID-compliant, thread-safe SQLite persistence layer with WAL journaling,
explicit schemas, atomic transaction management, and automated migration from legacy JSON store.
"""
import os
import re
import json
import sqlite3
import threading
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger("prescription_db_sqlite")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", "persistence")
os.makedirs(DATA_DIR, exist_ok=True)
SQLITE_DB_FILE = os.path.join(DATA_DIR, "prescriptions.db")
JSON_DB_FILE = os.path.join(DATA_DIR, "prescriptions_db.json")

_SQLITE_LOCK = threading.RLock()

class SQLitePrescriptionDatabase:
    def __init__(self, db_path: str = SQLITE_DB_FILE):
        self.db_path = db_path
        self._init_db()
        self._seed_medical_knowledge_if_empty()
        self._migrate_if_needed()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        # Enable Write-Ahead Logging for high concurrency
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self):
        with _SQLITE_LOCK:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS prescriptions (
                        scan_id TEXT PRIMARY KEY,
                        timestamp TEXT NOT NULL,
                        status TEXT NOT NULL,
                        processing_time_ms INTEGER NOT NULL,
                        overall_confidence REAL NOT NULL,
                        image_filename TEXT,
                        image_reference TEXT,
                        clinic_name TEXT,
                        patient_info TEXT,
                        raw_payload TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS audit_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        scan_id TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        reviewer_id TEXT NOT NULL,
                        action TEXT NOT NULL,
                        corrected_medicine_name TEXT,
                        corrected_strength TEXT,
                        corrected_dosage_form TEXT,
                        rejection_reason TEXT,
                        notes TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (scan_id) REFERENCES prescriptions(scan_id)
                    );
                """)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS medical_abbreviations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        abbreviation TEXT NOT NULL UNIQUE,
                        possible_expansions TEXT NOT NULL,
                        domain_context TEXT NOT NULL,
                        language_regional_context TEXT,
                        source TEXT NOT NULL,
                        review_status TEXT DEFAULT 'VERIFIED',
                        is_ambiguous INTEGER DEFAULT 0,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS drug_terminology (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        generic_name TEXT NOT NULL,
                        brand_aliases TEXT NOT NULL,
                        spelling_variants TEXT,
                        strength TEXT,
                        dosage_form TEXT,
                        route TEXT,
                        external_id TEXT,
                        source TEXT NOT NULL,
                        last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS clinical_concepts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        concept_term TEXT NOT NULL,
                        synonyms TEXT NOT NULL,
                        abbreviations TEXT,
                        standard_id TEXT,
                        source TEXT NOT NULL,
                        review_status TEXT DEFAULT 'VERIFIED',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_abbr_abbreviation ON medical_abbreviations(abbreviation);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_drug_generic ON drug_terminology(generic_name);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_concept_term ON clinical_concepts(concept_term);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_prescriptions_status ON prescriptions(status);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_scan_id ON audit_logs(scan_id);")
                conn.commit()
            self._seed_medical_knowledge_if_empty()

    def _migrate_if_needed(self):
        with _SQLITE_LOCK:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM prescriptions;")
                count = cursor.fetchone()[0]

                # If SQLite table is empty and legacy JSON exists, perform seamless migration
                if count == 0 and os.path.exists(JSON_DB_FILE):
                    logger.info("[DB_MIGRATION] Migrating legacy JSON database to SQLite...")
                    try:
                        with open(JSON_DB_FILE, "r", encoding="utf-8") as f:
                            json_data = json.load(f)

                        prescriptions = json_data.get("prescriptions", {})
                        audit_logs = json_data.get("audit_logs", [])

                        for scan_id, p in prescriptions.items():
                            cursor.execute("""
                                INSERT OR REPLACE INTO prescriptions 
                                (scan_id, timestamp, status, processing_time_ms, overall_confidence, image_filename, image_reference, clinic_name, patient_info, raw_payload)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """, (
                                p.get("scan_id", scan_id),
                                p.get("timestamp", ""),
                                p.get("status", "NEEDS_HUMAN_REVIEW"),
                                int(p.get("processing_time_ms", 0)),
                                float(p.get("overall_confidence", 0.0)),
                                p.get("image_filename"),
                                p.get("image_reference"),
                                p.get("clinic_name"),
                                json.dumps(p.get("patient_info", {})),
                                json.dumps(p)
                            ))

                        for a in audit_logs:
                            cursor.execute("""
                                INSERT INTO audit_logs 
                                (scan_id, timestamp, reviewer_id, action, corrected_medicine_name, corrected_strength, corrected_dosage_form, rejection_reason, notes)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """, (
                                a.get("scan_id"),
                                a.get("timestamp"),
                                a.get("reviewer_id"),
                                a.get("action"),
                                a.get("corrected_medicine_name"),
                                a.get("corrected_strength"),
                                a.get("corrected_dosage_form"),
                                a.get("rejection_reason"),
                                a.get("notes")
                            ))

                        conn.commit()
                        logger.info(f"[DB_MIGRATION_SUCCESS] Migrated {len(prescriptions)} prescriptions and {len(audit_logs)} audit records to SQLite.")

                    except Exception as e:
                        logger.error(f"[DB_MIGRATION_FAILED] Error migrating JSON to SQLite: {e}")

    def save_prescription(self, scan_data: Dict[str, Any]):
        with _SQLITE_LOCK:
            scan_id = scan_data["scan_id"]
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO prescriptions 
                    (scan_id, timestamp, status, processing_time_ms, overall_confidence, image_filename, image_reference, clinic_name, patient_info, raw_payload)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """, (
                    scan_id,
                    scan_data.get("timestamp", ""),
                    scan_data.get("status", "NEEDS_HUMAN_REVIEW"),
                    int(scan_data.get("processing_time_ms", 0)),
                    float(scan_data.get("overall_confidence", 0.0)),
                    scan_data.get("image_filename"),
                    scan_data.get("image_reference"),
                    scan_data.get("clinic_name"),
                    json.dumps(scan_data.get("patient_info", {})),
                    json.dumps(scan_data)
                ))
                conn.commit()

    def get_prescription(self, scan_id: str) -> Optional[Dict[str, Any]]:
        with _SQLITE_LOCK:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT raw_payload FROM prescriptions WHERE scan_id = ?;", (scan_id,))
                row = cursor.fetchone()
                if row:
                    return json.loads(row["raw_payload"])
                return None

    def list_prescriptions(self) -> List[Dict[str, Any]]:
        with _SQLITE_LOCK:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT raw_payload FROM prescriptions ORDER BY created_at DESC;")
                rows = cursor.fetchall()
                return [json.loads(row["raw_payload"]) for row in rows]

    def save_audit_record(self, record: Dict[str, Any]):
        with _SQLITE_LOCK:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                scan_id = record.get("scan_id")
                action = record.get("action")

                cursor.execute("""
                    INSERT INTO audit_logs 
                    (scan_id, timestamp, reviewer_id, action, corrected_medicine_name, corrected_strength, corrected_dosage_form, rejection_reason, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """, (
                    scan_id,
                    record.get("timestamp"),
                    record.get("reviewer_id"),
                    action,
                    record.get("corrected_medicine_name"),
                    record.get("corrected_strength"),
                    record.get("corrected_dosage_form"),
                    record.get("rejection_reason"),
                    record.get("notes")
                ))

                # Update prescription status in transaction
                cursor.execute("SELECT raw_payload FROM prescriptions WHERE scan_id = ?;", (scan_id,))
                row = cursor.fetchone()
                if row:
                    p = json.loads(row["raw_payload"])
                    p["status"] = "VERIFIED_BY_PHARMACIST" if action in ["ACCEPT", "APPROVE", "CORRECT"] else "REJECTED_BY_PHARMACIST"
                    p["reviewer_decision"] = record

                    cursor.execute("""
                        UPDATE prescriptions 
                        SET status = ?, raw_payload = ?
                        WHERE scan_id = ?;
                    """, (p["status"], json.dumps(p), scan_id))

                conn.commit()

    def list_audit_records(self) -> List[Dict[str, Any]]:
        with _SQLITE_LOCK:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT scan_id, timestamp, reviewer_id, action, corrected_medicine_name, 
                           corrected_strength, corrected_dosage_form, rejection_reason, notes
                    FROM audit_logs ORDER BY id ASC;
                """)
                rows = cursor.fetchall()
                return [dict(row) for row in rows]

    def _seed_medical_knowledge_if_empty(self):
        with _SQLITE_LOCK:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM medical_abbreviations;")
                if cursor.fetchone()[0] == 0:
                    abbrevs = [
                        ("BD", json.dumps(["Bis in die (Twice daily)"]), "DOSAGE_FREQUENCY", "Latin / Indian Prescribing", "Indian Medical Council / Pharmacopeia", "VERIFIED", 0),
                        ("TDS", json.dumps(["Ter in die (Three times daily)"]), "DOSAGE_FREQUENCY", "Latin / Indian Prescribing", "Pharmacopeia", "VERIFIED", 0),
                        ("QID", json.dumps(["Quater in die (Four times daily)"]), "DOSAGE_FREQUENCY", "Latin / Indian Prescribing", "Pharmacopeia", "VERIFIED", 0),
                        ("OD", json.dumps(["Omne in die (Once daily)", "Oculus Dexter (Right eye)"]), "DOSAGE_FREQUENCY_OR_OPHTHALMIC", "Latin / Indian Prescribing", "Pharmacopeia", "VERIFIED", 1),
                        ("HS", json.dumps(["Hora Somni (At bedtime)"]), "DOSAGE_TIMING", "Latin / Indian Prescribing", "Pharmacopeia", "VERIFIED", 0),
                        ("SOS", json.dumps(["Si opus sit (As needed / Emergency)"]), "DOSAGE_CONDITIONAL", "Latin / Indian Prescribing", "Pharmacopeia", "VERIFIED", 0),
                        ("Tab", json.dumps(["Tablet"]), "DOSAGE_FORM", "Standard Medical Abbreviation", "Pharmacopeia", "VERIFIED", 0),
                        ("Cap", json.dumps(["Capsule"]), "DOSAGE_FORM", "Standard Medical Abbreviation", "Pharmacopeia", "VERIFIED", 0),
                        ("Inj", json.dumps(["Injection"]), "DOSAGE_FORM", "Standard Medical Abbreviation", "Pharmacopeia", "VERIFIED", 0),
                        ("Syr", json.dumps(["Syrup"]), "DOSAGE_FORM", "Standard Medical Abbreviation", "Pharmacopeia", "VERIFIED", 0),
                        ("PO", json.dumps(["Per Os (By mouth / Oral)"]), "ADMINISTRATION_ROUTE", "Latin / Medical", "Pharmacopeia", "VERIFIED", 0),
                        ("PC", json.dumps(["Post Cibum (After meals)"]), "DOSAGE_TIMING", "Latin / Medical", "Pharmacopeia", "VERIFIED", 0),
                        ("AC", json.dumps(["Ante Cibum (Before meals)"]), "DOSAGE_TIMING", "Latin / Medical", "Pharmacopeia", "VERIFIED", 0),
                        ("STAT", json.dumps(["Statim (Immediately / Single dose)"]), "DOSAGE_TIMING", "Latin / Medical", "Pharmacopeia", "VERIFIED", 0),
                        ("PRN", json.dumps(["Pro Re Nata (As required)"]), "DOSAGE_CONDITIONAL", "Latin / Medical", "Pharmacopeia", "VERIFIED", 0),
                        ("IV", json.dumps(["Intravenous"]), "ADMINISTRATION_ROUTE", "Medical Standard", "Pharmacopeia", "VERIFIED", 0),
                        ("IM", json.dumps(["Intramuscular"]), "ADMINISTRATION_ROUTE", "Medical Standard", "Pharmacopeia", "VERIFIED", 0),
                        ("mcg", json.dumps(["Microgram"]), "UNIT_OF_MEASURE", "Medical Standard", "Pharmacopeia", "VERIFIED", 0),
                    ]
                    cursor.executemany("""
                        INSERT OR IGNORE INTO medical_abbreviations 
                        (abbreviation, possible_expansions, domain_context, language_regional_context, source, review_status, is_ambiguous)
                        VALUES (?, ?, ?, ?, ?, ?, ?);
                    """, abbrevs)

                cursor.execute("SELECT COUNT(*) FROM drug_terminology;")
                if cursor.fetchone()[0] == 0:
                    drugs = [
                        ("Amoxicillin and Clavulanic Acid", json.dumps(["Augmentin", "Clavam", "Moxikind-CV", "Advent"]), json.dumps(["Amoxycillin", "Amoxicilin", "Clavulanate"]), "625mg", "Tablet", "Oral", "RxNorm: 200345", "Indian National Formulary / RxNorm"),
                        ("Paracetamol", json.dumps(["Dolo 650", "Calpol", "Crocin", "Pacimol"]), json.dumps(["Acetaminophen", "PCM"]), "650mg", "Tablet", "Oral", "RxNorm: 161", "Indian National Formulary / RxNorm"),
                        ("Omeprazole", json.dumps(["Omez", "Omee", "Ocid"]), json.dumps(["Omeprazol"]), "20mg", "Capsule", "Oral", "RxNorm: 7646", "Indian National Formulary / RxNorm"),
                        ("Pantoprazole", json.dumps(["Pan 40", "Pantocid", "Pantodac"]), json.dumps(["Pantoprazol"]), "40mg", "Tablet", "Oral", "RxNorm: 40790", "Indian National Formulary / RxNorm"),
                        ("Azithromycin", json.dumps(["Azithral", "Azee", "Zady"]), json.dumps(["Azithromycine"]), "500mg", "Tablet", "Oral", "RxNorm: 18631", "Indian National Formulary / RxNorm"),
                        ("Metformin", json.dumps(["Glycomet", "Gluconorm", "Glyciphage"]), json.dumps(["Metformin Hydrochloride"]), "500mg", "Tablet", "Oral", "RxNorm: 6809", "Indian National Formulary / RxNorm"),
                        ("Amlodipine", json.dumps(["Amlong", "Stamlo", "Amlopin"]), json.dumps(["Amlodipine Besylate"]), "5mg", "Tablet", "Oral", "RxNorm: 17767", "Indian National Formulary / RxNorm"),
                        ("Atorvastatin", json.dumps(["Atorva", "Lipagrant", "Storvas"]), json.dumps(["Atorvastatin Calcium"]), "10mg", "Tablet", "Oral", "RxNorm: 83367", "Indian National Formulary / RxNorm")
                    ]
                    cursor.executemany("""
                        INSERT INTO drug_terminology 
                        (generic_name, brand_aliases, spelling_variants, strength, dosage_form, route, external_id, source)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                    """, drugs)

                cursor.execute("SELECT COUNT(*) FROM clinical_concepts;")
                if cursor.fetchone()[0] == 0:
                    concepts = [
                        ("Bacterial Respiratory Tract Infection", json.dumps(["RTI", "Bronchitis", "Pneumonia"]), json.dumps(["RTI", "LRTI", "URTI"]), "SNOMED-CT: 195662009", "SNOMED CT / ICD-10", "VERIFIED"),
                        ("Essential Hypertension", json.dumps(["High Blood Pressure", "Hypertension"]), json.dumps(["HTN"]), "SNOMED-CT: 59621000", "SNOMED CT / ICD-10", "VERIFIED"),
                        ("Type 2 Diabetes Mellitus", json.dumps(["Diabetes", "T2D", "Non-Insulin Dependent Diabetes"]), json.dumps(["T2DM", "NIDDM"]), "SNOMED-CT: 44054006", "SNOMED CT / ICD-10", "VERIFIED"),
                        ("Acid Peptic Disease / GERD", json.dumps(["Gastroesophageal Reflux", "Acidity", "Gastritis"]), json.dumps(["APD", "GERD"]), "SNOMED-CT: 235595009", "SNOMED CT / ICD-10", "VERIFIED"),
                        ("Pyrexia / Fever", json.dumps(["Fever", "Febrile Illness"]), json.dumps(["PUO"]), "SNOMED-CT: 386661006", "SNOMED CT / ICD-10", "VERIFIED")
                    ]
                    cursor.executemany("""
                        INSERT INTO clinical_concepts 
                        (concept_term, synonyms, abbreviations, standard_id, source, review_status)
                        VALUES (?, ?, ?, ?, ?, ?);
                    """, concepts)

                conn.commit()

    def search_abbreviations(self, query: str = "") -> List[Dict[str, Any]]:
        with _SQLITE_LOCK:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if query.strip():
                    cursor.execute("""
                        SELECT * FROM medical_abbreviations 
                        WHERE abbreviation LIKE ? OR possible_expansions LIKE ?
                        ORDER BY abbreviation ASC;
                    """, (f"%{query.strip()}%", f"%{query.strip()}%"))
                else:
                    cursor.execute("SELECT * FROM medical_abbreviations ORDER BY abbreviation ASC;")
                rows = cursor.fetchall()
                results = []
                for row in rows:
                    r = dict(row)
                    r["possible_expansions"] = json.loads(r["possible_expansions"]) if r.get("possible_expansions") else []
                    r["is_ambiguous"] = bool(r.get("is_ambiguous", 0))
                    results.append(r)
                return results

    def search_drugs(self, query: str = "") -> List[Dict[str, Any]]:
        with _SQLITE_LOCK:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                clean_q = query.strip()
                results = []
                seen_brands = set()

                if not clean_q:
                    cursor.execute("SELECT * FROM drug_terminology ORDER BY generic_name ASC LIMIT 10;")
                    rows = cursor.fetchall()
                    for row in rows:
                        r = dict(row)
                        r["brand_aliases"] = json.loads(r["brand_aliases"]) if r.get("brand_aliases") else []
                        results.append(r)
                    return results

                # Filter noise tokens like "Tab", "T.", "1-0-0", etc.
                tokens = [t for t in re.split(r'[\s,.\-+/\(\)]+', clean_q) if len(t) >= 2]
                meaningful_tokens = [
                    t for t in tokens 
                    if t.upper() not in ("TAB", "CAP", "SYP", "INJ", "GEL", "OINT", "RX", "1", "2", "3", "4", "5", "1-0-0", "0-0-1", "1-0-1", "3D", "5D", "MG", "ML", "BF", "AF")
                ]

                # Step 1: Search curated drug_terminology table
                where_clauses = ["generic_name LIKE ? OR brand_aliases LIKE ? OR spelling_variants LIKE ?"]
                params = [f"%{clean_q}%", f"%{clean_q}%", f"%{clean_q}%"]
                for t in meaningful_tokens:
                    where_clauses.append("generic_name LIKE ? OR brand_aliases LIKE ? OR spelling_variants LIKE ?")
                    params.extend([f"%{t}%", f"%{t}%", f"%{t}%"])

                sql = f"SELECT * FROM drug_terminology WHERE {' OR '.join(where_clauses)} LIMIT 10;"
                cursor.execute(sql, params)
                for row in cursor.fetchall():
                    r = dict(row)
                    b_list = json.loads(r["brand_aliases"]) if r.get("brand_aliases") else []
                    b_primary = b_list[0] if b_list else r["generic_name"]
                    seen_brands.add(b_primary.lower())
                    results.append({
                        "id": r["id"],
                        "brand_name": b_primary,
                        "brand_aliases": b_list,
                        "generic_name": r["generic_name"],
                        "dosage_form": r.get("dosage_form", "Tablet"),
                        "strength": r.get("strength", "Not specified"),
                        "mrp_inr": 65.00,
                        "manufacturer": r.get("source", "Standard Formulary"),
                        "substitutes": ""
                    })

                # Step 2: Search exhaustive 253k indian_medicine_catalog table
                cat_clauses = ["medicine_name LIKE ? OR brand_name LIKE ? OR generic_name LIKE ?"]
                cat_params = [f"{clean_q}%", f"{clean_q}%", f"{clean_q}%"]
                for t in meaningful_tokens:
                    cat_clauses.append("brand_name LIKE ? OR medicine_name LIKE ? OR generic_name LIKE ?")
                    cat_params.extend([f"{t}%", f"%{t}%", f"%{t}%"])

                cat_sql = f"""
                    SELECT id, medicine_name, brand_name, generic_name, strength, dosage_form, mrp_inr, manufacturer, substitutes 
                    FROM indian_medicine_catalog 
                    WHERE {' OR '.join(cat_clauses)} 
                    ORDER BY CASE 
                        WHEN brand_name LIKE ? THEN 1
                        WHEN medicine_name LIKE ? THEN 2
                        WHEN generic_name LIKE ? THEN 3
                        ELSE 4 END, mrp_inr ASC 
                    LIMIT 15;
                """
                cursor.execute(cat_sql, cat_params + [f"{clean_q}%", f"{clean_q}%", f"{clean_q}%"])
                for row in cursor.fetchall():
                    b_name = row["brand_name"]
                    if b_name.lower() in seen_brands:
                        continue
                    seen_brands.add(b_name.lower())
                    med_name = row["medicine_name"] or ""
                    low_name = med_name.lower()
                    if "capsule" in low_name or "cap " in low_name:
                        d_form = "Capsule"
                    elif "syrup" in low_name or "suspension" in low_name or "syp" in low_name:
                        d_form = "Syrup"
                    elif "drop" in low_name:
                        d_form = "Drops"
                    elif "inj" in low_name:
                        d_form = "Injection"
                    elif "gel" in low_name or "cream" in low_name or "ointment" in low_name:
                        d_form = "Topical"
                    else:
                        d_form = "Tablet"

                    results.append({
                        "id": row["id"],
                        "brand_name": b_name,
                        "brand_aliases": [b_name],
                        "generic_name": row["generic_name"],
                        "dosage_form": d_form,
                        "strength": row["strength"] or "Not specified",
                        "mrp_inr": row["mrp_inr"],
                        "manufacturer": row["manufacturer"],
                        "substitutes": row["substitutes"]
                    })

                return results

    def search_concepts(self, query: str = "") -> List[Dict[str, Any]]:
        with _SQLITE_LOCK:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if query.strip():
                    cursor.execute("""
                        SELECT * FROM clinical_concepts 
                        WHERE concept_term LIKE ? OR synonyms LIKE ? OR abbreviations LIKE ?
                        ORDER BY concept_term ASC;
                    """, (f"%{query.strip()}%", f"%{query.strip()}%", f"%{query.strip()}%"))
                else:
                    cursor.execute("SELECT * FROM clinical_concepts ORDER BY concept_term ASC;")
                rows = cursor.fetchall()
                results = []
                for row in rows:
                    r = dict(row)
                    r["synonyms"] = json.loads(r["synonyms"]) if r.get("synonyms") else []
                    r["abbreviations"] = json.loads(r["abbreviations"]) if r.get("abbreviations") else []
                    results.append(r)
                return results

# Singleton SQLite database instance
db = SQLitePrescriptionDatabase()

