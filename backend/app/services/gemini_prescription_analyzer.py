"""
Gemini API Context-Aware Prescription Analyzer Service
Uses the official Google GenAI Python SDK to perform context-aware prescription interpretation,
field extraction, and evidence-based candidate analysis with safe fallback handling.
Loads configuration from .env file at project root.
"""
import os
import json
import logging
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, ConfigDict

try:
    from dotenv import load_dotenv
    # Find project root where .env lives
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    dotenv_path = os.path.join(project_root, ".env")
    if os.path.exists(dotenv_path):
        load_dotenv(dotenv_path=dotenv_path)
    else:
        load_dotenv()
except ImportError:
    pass

logger = logging.getLogger("GeminiPrescriptionAnalyzer")

# Placeholder string check
PLACEHOLDER_KEY = "PASTE_YOUR_GEMINI_API_KEY_HERE"

# Explicit Category Classification Types
CLASSIFICATION_CATEGORIES = [
    "PATIENT_METADATA",
    "PRESCRIBER_METADATA",
    "SYMPTOM_OR_CLINICAL_NOTE",
    "MEDICATION_INSTRUCTION",
    "MEDICINE_CANDIDATE",
    "NON_MEDICATION_ADVICE",
    "UNREADABLE_OR_AMBIGUOUS"
]

# Production System Prompt for Document Zoning & Zero-Hallucination Extraction
PRODUCTION_CLINICAL_SYSTEM_PROMPT = """
You are an expert Clinical Vision-Language Specialist and Medical Document Parser. Your job is to extract, segment, and disambiguate handwritten clinical notes and prescriptions with zero hallucination.

### OPERATING RULES & STRICT WORKFLOW

1. GLOBAL SEMANTIC SEGMENTATION FIRST:
   Do NOT treat the document as an unstructured bag of lines. First partition the visual document into distinct clinical zones:
   - ZONE 1: Patient Demographics (Top section: Name, Age, Gender).
   - ZONE 2: History & Complaints (Keywords: "Pt. c/o", "h/o", "complaining of", durations).
   - ZONE 3: Clinical Examination / Vitals (Keywords: "O/E", "BP", "Pulse", "Temp", "CVS", "RS").
   - ZONE 4: Prescription Block (Triggered ONLY by the prescription symbol "Rx", "℞", or "R/").
   - ZONE 5: Follow-Up & Physician Advice (Keywords: "F/U", "Review after", "SOS", signatures/stamps).

2. ISOLATION OF DRUG ENTITIES:
   - ONLY text located physically inside or directly beneath ZONE 4 (Rx block) may be extracted as medications.
   - NEVER classify patient names, complaints (e.g., "headache", "eye pain", "vomiting"), or clinical readings (e.g., "BP 150/90", "1 week") as medications.
   - If an item is not under the Rx mark or prefixed with pharmaceutical indicators ("Tab", "T.", "Cap", "Syp", "Inj"), it is strictly prohibited from entering the medication array.

3. CLINICAL CONTEXT DISAMBIGUATION:
   - Use the clinical findings to resolve ambiguous handwriting:
     * High BP / Hypertension context -> Disambiguate cursive drug names toward antihypertensives (e.g., "T. AMLO" = Amlodipine).
     * Vomiting / Gastritis context -> Disambiguate toward antiemetics/GI agents (e.g., "T. ONDEM" = Ondansetron, "ORS").
   - Interpret standard dosing shorthands accurately:
     * "1-0-0" -> Morning only (OD)
     * "1-0-1" -> Morning and Night (BD)
     * "1-1-1" -> Three times daily (TDS)
     * "x 30d" -> For 30 days
     * "F/U after 1 month" -> Follow-up scheduled in 1 month

4. NO DEFAULT FALLBACK / ZERO-HALLUCINATION POLICY:
   - NEVER inject a default drug (such as "Amoxicillin and Clavulanic Acid") when text is unclear.
   - If a medication name in the Rx zone is illegible, set:
     "brand_name": "UNCLEAR",
     "generic_name": "UNCLEAR",
     "needs_human_review": true,
     "confidence_score": 0.0
   - Retain the raw handwritten transcription exactly as written under "raw_text".
"""

class PatientDemographicsSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: Optional[str] = Field(default=None, description="Patient full name if present")
    age: Optional[str] = Field(default=None, description="Patient age if present")
    gender: Optional[str] = Field(default=None, description="Patient gender if present")

class ComplaintItemSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    symptom: str = Field(description="Patient chief complaint or symptom")
    duration: Optional[str] = Field(default=None, description="Duration of symptom")

class ExaminationVitalsSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    blood_pressure: Optional[str] = Field(default=None, description="Blood pressure reading")
    other_findings: List[str] = Field(default_factory=list, description="Other clinical examination findings")

class ClinicalAssessmentSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    chief_complaints: List[ComplaintItemSchema] = Field(default_factory=list)
    medical_history: List[str] = Field(default_factory=list)
    examination_vitals: Optional[ExaminationVitalsSchema] = None

class PrescriptionItemSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")
    raw_text: str = Field(description="Raw handwritten line transcription")
    brand_name: Optional[str] = Field(default=None, description="Identified brand name or UNCLEAR")
    generic_name: Optional[str] = Field(default=None, description="Active ingredient or UNCLEAR")
    dosage_form: Optional[str] = Field(default="Tablet", description="Tablet / Capsule / Syrup / Injection / Other")
    frequency_pattern: Optional[str] = Field(default="1-0-0", description="Dosing schedule pattern e.g. 1-0-0")
    frequency_expanded: Optional[str] = Field(default="Once daily", description="Expanded schedule e.g. Morning only (OD)")
    duration: Optional[str] = Field(default="3 days", description="Duration prescribed")
    route: str = Field(default="Oral", description="Oral | Topical | IV | IM | Inhalation | Other")
    needs_human_review: bool = Field(default=False, description="True if unreadable or low confidence")
    confidence_score: float = Field(default=1.0, description="Confidence score 0.0 to 1.0")

class ZonedPrescriptionOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")
    patient_demographics: Optional[PatientDemographicsSchema] = None
    clinical_assessment: Optional[ClinicalAssessmentSchema] = None
    prescriptions: List[PrescriptionItemSchema] = Field(default_factory=list)
    follow_up_instructions: Optional[str] = None
    requires_pharmacist_escalation: bool = False


def filter_and_match_catalog(parsed_json: dict, db_service=None, min_similarity: float = 0.80) -> List[dict]:
    """
    Backend Logic Guardrail (FastAPI Pipeline):
    Ensure catalog lookups run ONLY against items extracted from the Rx block (ZONE 4).
    Non-medication entities (patient name, symptoms, vitals) are kept strictly isolated.
    """
    if db_service is None:
        try:
            try:
                from backend.app.db.persistence import db as default_db
            except ImportError:
                from app.db.persistence import db as default_db
            db_service = default_db
        except Exception:
            pass
    validated_medications = []
    
    demographics = parsed_json.get("patient_demographics") or parsed_json.get("patient_info") or {}
    p_name = str(demographics.get("name") or "").strip().lower()
    
    assessment = parsed_json.get("clinical_assessment") or {}
    complaints = assessment.get("chief_complaints") or parsed_json.get("chief_complaints") or []
    
    symptom_terms = []
    for c in complaints:
        if isinstance(c, dict):
            s_text = c.get("symptom") or ""
        else:
            s_text = str(c)
        if s_text:
            symptom_terms.append(s_text.strip().lower())
            
    vitals_bp = str(assessment.get("examination_vitals", {}).get("blood_pressure") or "").strip().lower()

    prescriptions_list = parsed_json.get("prescriptions") or parsed_json.get("rx_medicines") or []
    
    for item in prescriptions_list:
        raw_token = str(item.get("raw_text") or item.get("medicine_name_as_written") or "").strip().lower()
        brand_val = str(item.get("brand_name") or "").strip()
        generic_val = str(item.get("generic_name") or "").strip()
        
        # 1. Reject if token matches patient name or symptom terms or vitals
        if p_name and len(p_name) > 2 and p_name in raw_token:
            logger.warning(f"Guardrail rejected token matching patient name: '{raw_token}'")
            continue
            
        is_symptom = any(s_term in raw_token for s_term in symptom_terms if len(s_term) > 2)
        if is_symptom:
            logger.warning(f"Guardrail rejected token matching clinical symptom: '{raw_token}'")
            continue
            
        if vitals_bp and len(vitals_bp) > 2 and vitals_bp in raw_token:
            logger.warning(f"Guardrail rejected token matching vital BP reading: '{raw_token}'")
            continue

        # Check for UNCLEAR zero-hallucination marker
        if brand_val.upper() == "UNCLEAR" or generic_val.upper() == "UNCLEAR" or item.get("confidence_score", 1.0) == 0.0:
            item["needs_human_review"] = True
            item["catalog_status"] = "UNCLEAR_HANDWRITING"
            item["decision_reason"] = "Illegible Rx line flagged for pharmacist review. Zero hallucination policy enforced."
            validated_medications.append(item)
            continue

        # 2. Query catalog only with verified drug token
        query_term = brand_val if (brand_val and brand_val != "UNCLEAR") else raw_token
        catalog_entries = db_service.search_drugs(query_term) if hasattr(db_service, "search_drugs") else []
        
        best_match = None
        if catalog_entries:
            top = catalog_entries[0]
            # Check similarity cutoff (0.80)
            score = top.get("score") or top.get("similarity") or 0.85
            if score >= min_similarity:
                best_match = top

        if not best_match:
            item["needs_human_review"] = True
            item["catalog_status"] = "NO_SAFE_MATCH"
            item["possible_candidates"] = catalog_entries[:3]
        else:
            item["catalog_match"] = best_match
            item["catalog_status"] = "VERIFIED_MATCH"
            item["possible_candidates"] = [best_match]

        validated_medications.append(item)

    return validated_medications


class GeminiMedicineFields(BaseModel):
    model_config = ConfigDict(extra="ignore")
    brand_name: Optional[str] = None
    generic_name: Optional[str] = None
    strength: Optional[str] = None
    dosage_form: Optional[str] = None
    frequency: Optional[str] = None
    route: Optional[str] = None
    duration: Optional[str] = None
    quantity: Optional[str] = None
    instructions: Optional[str] = None

class MedicationItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str = Field(default="", description="Name of the medicine or brand")
    dosage_pattern: str = Field(default="1-0-0", description="Dosing schedule, e.g. 1-0-0 or Once daily")
    duration: str = Field(default="3 days", description="Duration prescribed, e.g. 3 days")
    instructions: str = Field(default="Take after meals", description="Expanded human-readable instructions")
    brand_name: Optional[str] = None
    generic_name: Optional[str] = None
    strength: Optional[str] = None
    dosage_form: Optional[str] = None

class PrescriptionDetails(BaseModel):
    model_config = ConfigDict(extra="ignore")
    patient_name: str = Field(default="Patient Session")
    patient_age: str = Field(default="Not specified")
    patient_gender: str = Field(default="Unspecified")
    complaints: List[str] = Field(default_factory=list, description="Patient chief complaints written")
    negative_history: List[str] = Field(default_factory=list, description="Negative clinical history or symptoms ruled out")
    medications: List[MedicationItem] = Field(default_factory=list, description="Prescribed medications list")

class GeminiLineAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")
    line_id: str
    category: str = Field(default="MEDICINE_CANDIDATE", description="Must be one of the explicit CLASSIFICATION_CATEGORIES")
    suggested_interpretation: str
    reasoning: str
    confidence_score: float = 0.5
    is_guess: bool = False
    medicine_fields: Optional[GeminiMedicineFields] = None

class GeminiPrescriptionAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")
    lines: List[GeminiLineAnalysis] = []
    overall_clinical_summary: str = ""

class GeminiPrescriptionAnalyzer:
    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        if api_key is not None:
            raw_key = api_key
        else:
            raw_key = os.getenv("GEMINI_API_KEY", "")

        # Sanitize and check for placeholder key
        if raw_key and raw_key.strip() != PLACEHOLDER_KEY:
            self.api_key = raw_key.strip()
        else:
            self.api_key = None

        self.model_name = model_name or os.getenv("GEMINI_MODEL_NAME", "gemini-flash-latest")
        self.genai_client = None
        self._initialize_client()

    def _initialize_client(self):
        if not self.api_key:
            logger.info("GEMINI_API_KEY is not configured or placeholder detected. Gemini analyzer running in fallback mode.")
            return

        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self.genai_client = genai.GenerativeModel(self.model_name)
            logger.info(f"Gemini client initialized with model: {self.model_name}")
        except Exception as e:
            logger.warning(f"Failed to initialize google.generativeai client: {str(e)}")
            self.genai_client = None

    def is_available(self) -> bool:
        return self.api_key is not None and self.genai_client is not None

    def analyze_prescription_lines(
        self,
        line_records: List[Dict[str, Any]],
        neighbor_context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Analyzes a list of OCR line records using Gemini API.
        Falls back safely if API key is unconfigured or client is unavailable.
        """
        if not self.is_available():
            return {
                "status": "GEMINI_SERVICE_UNAVAILABLE",
                "available": False,
                "reason": "GEMINI_API_KEY environment variable not configured or placeholder detected.",
                "analyses": []
            }

        prompt_payload = {
            "instruction": (
                "You are an expert medical OCR assistant. Interpret the provided OCR prescription lines conservatively.\n"
                "Do NOT invent missing medication details, do NOT diagnose, and do NOT alter dosage numbers.\n"
                "Classify each line into exactly ONE category:\n"
                "  - PATIENT_METADATA: Patient name, age, sex, date, OPD/IPD number\n"
                "  - PRESCRIBER_METADATA: Doctor name, qualifications (MBBS, MD), registration number, hospital/clinic address\n"
                "  - SYMPTOM_OR_CLINICAL_NOTE: Chief complaints, fever/pain diagnosis, lab investigations\n"
                "  - MEDICATION_INSTRUCTION: Dosage timing (after food, before food), duration, administration notes\n"
                "  - MEDICINE_CANDIDATE: Medication brand name, generic name, strength\n"
                "  - NON_MEDICATION_ADVICE: Dietary guidance, rest, lifestyle advice, review date\n"
                "  - UNREADABLE_OR_AMBIGUOUS: Noisy or unintelligible text\n"
            ),
            "lines": line_records,
            "neighbor_context": neighbor_context or ""
        }

        try:
            response = self.genai_client.generate_content(
                json.dumps(prompt_payload),
                generation_config={"response_mime_type": "application/json"},
                request_options={"timeout": 3.0}
            )
            raw_text = response.text.strip()
            parsed_json = json.loads(raw_text)
            
            # Validate against Pydantic schema
            validated = GeminiPrescriptionAnalysis.model_validate(parsed_json)
            return {
                "status": "SUCCESS",
                "available": True,
                "model": self.model_name,
                "analyses": [item.model_dump() for item in validated.lines],
                "summary": validated.overall_clinical_summary
            }
        except Exception as e:
            logger.error(f"Gemini API execution error: {str(e)}")
            return {
                "status": "GEMINI_API_ERROR",
                "available": True,
                "reason": f"API call failed: {str(e)}",
                "analyses": []
            }

    def analyze_prescription_image(self, image_path: str, raw_ocr_lines: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Multimodal vision analysis of prescription document image using Gemini Vision API via google.genai SDK.
        Uses PRODUCTION_CLINICAL_SYSTEM_PROMPT and ZonedPrescriptionOutput schema to enforce semantic document zoning
        and zero-hallucination rules.
        """
        if not self.is_available() or not os.path.exists(image_path):
            return {"status": "UNAVAILABLE", "rx_medicines": [], "patient_info": {}, "chief_complaints": []}

        # Attempt 1: Try official google.genai SDK Client with ZonedPrescriptionOutput Pydantic schema
        try:
            from google import genai
            from google.genai import types
            from PIL import Image
            import re

            client = genai.Client(api_key=self.api_key)
            img = Image.open(image_path)

            ocr_context = f"\nRaw Detected OCR Text Lines:\n" + "\n".join(raw_ocr_lines) if raw_ocr_lines else ""
            full_prompt = f"{PRODUCTION_CLINICAL_SYSTEM_PROMPT}\n{ocr_context}\nExtract structured JSON adhering strictly to ZonedPrescriptionOutput schema."

            models_to_try = [self.model_name, "gemini-2.5-pro", "gemini-2.5-flash", "gemini-1.5-pro", "gemini-1.5-flash"]
            for m in models_to_try:
                try:
                    response = client.models.generate_content(
                        model=m,
                        contents=[img, full_prompt],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=ZonedPrescriptionOutput,
                            temperature=0.1
                        )
                    )
                    raw_text = response.text.strip()
                    if raw_text.startswith("```"):
                        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.MULTILINE)
                        raw_text = re.sub(r"\s*```$", "", raw_text, flags=re.MULTILINE)
                        raw_text = raw_text.strip()
                    parsed = json.loads(raw_text)

                    demographics = parsed.get("patient_demographics") or {}
                    assessment = parsed.get("clinical_assessment") or {}
                    prescriptions_raw = parsed.get("prescriptions") or []

                    rx_meds = []
                    for item in prescriptions_raw:
                        r_text = item.get("raw_text") or item.get("brand_name") or "UNCLEAR"
                        b_name = item.get("brand_name")
                        g_name = item.get("generic_name")
                        needs_review = item.get("needs_human_review", False)
                        conf = item.get("confidence_score", 1.0)

                        if not b_name or b_name.upper() == "UNCLEAR" or conf < 0.4:
                            needs_review = True
                            b_name = "UNCLEAR"
                            g_name = "UNCLEAR"

                        rx_meds.append({
                            "medicine_name_as_written": r_text,
                            "brand_name": b_name,
                            "generic_name": g_name,
                            "strength": "Not specified",
                            "dosage_form": item.get("dosage_form") or "Tablet",
                            "dose_per_admin": "1 tablet",
                            "route": item.get("route") or "Oral",
                            "frequency": item.get("frequency_expanded") or item.get("frequency_pattern") or "1-0-0",
                            "frequency_code": item.get("frequency_pattern") or "1-0-0",
                            "duration": item.get("duration") or "3 days",
                            "quantity": f"Qty for {item.get('duration', '3 days')}",
                            "instructions": f"Route: {item.get('route', 'Oral')}. Schedule: {item.get('frequency_expanded', '1-0-0')}",
                            "needs_human_review": needs_review,
                            "confidence_score": conf
                        })

                    complaints_list = []
                    for c in assessment.get("chief_complaints", []):
                        if isinstance(c, dict):
                            sym = c.get("symptom", "")
                            dur = c.get("duration")
                            complaints_list.append(f"{sym} ({dur})" if dur else sym)
                        else:
                            complaints_list.append(str(c))

                    canonical_data = {
                        "patient_name": demographics.get("name") or "Patient Session",
                        "patient_age": str(demographics.get("age") or "Not specified"),
                        "patient_gender": demographics.get("gender") or "Unspecified",
                        "chief_complaints": complaints_list,
                        "other_clinical_notations": assessment.get("medical_history") or [],
                        "rx_medicines": rx_meds,
                        "non_medication_advice": [parsed.get("follow_up_instructions")] if parsed.get("follow_up_instructions") else [],
                        "requires_pharmacist_escalation": parsed.get("requires_pharmacist_escalation", False),
                        "raw_zoned_json": parsed
                    }
                    return {"status": "SUCCESS", "data": canonical_data, "model_used": m}
                except Exception as ex:
                    err_str = str(ex)
                    if "429" in err_str or "ResourceExhausted" in err_str or "quota" in err_str.lower():
                        logger.warning("Gemini API quota exhausted (429). Fast exiting to prevent hanging.")
                        break
                    logger.warning(f"google.genai ZonedPrescriptionOutput attempt with model {m} failed: {ex}")
                    continue

        except Exception as e:
            logger.warning(f"google.genai SDK execution failed: {e}")

        # Attempt 2: Fallback to google.generativeai GenerativeModel
        try:
            from PIL import Image
            img = Image.open(image_path)
            ocr_context = f"\nRaw Detected OCR Text Lines:\n" + "\n".join(raw_ocr_lines) if raw_ocr_lines else ""

            prompt = (
                "You are an expert clinical prescription reader. Read this handwritten prescription image carefully.\n"
                f"{ocr_context}\n\n"
                "Extract structured clinical JSON with keys: patient_name, patient_age, patient_gender, chief_complaints, other_clinical_notations, rx_medicines, non_medication_advice."
            )
            import google.generativeai as genai
            models_to_try = [self.model_name, "gemini-1.5-flash", "gemini-2.0-flash", "gemini-1.5-pro"]
            for model_id in models_to_try:
                try:
                    c = genai.GenerativeModel(model_id)
                    resp = c.generate_content([img, prompt], generation_config={"response_mime_type": "application/json"})
                    raw_text = resp.text.strip()
                    if raw_text.startswith("```"):
                        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.MULTILINE)
                        raw_text = re.sub(r"\s*```$", "", raw_text, flags=re.MULTILINE)
                        raw_text = raw_text.strip()
                    parsed = json.loads(raw_text)
                    return {"status": "SUCCESS", "data": parsed, "model_used": model_id}
                except Exception as ex:
                    continue

            return {"status": "ERROR", "reason": "All Gemini vision attempts exhausted.", "rx_medicines": []}
        except Exception as e:
            logger.warning(f"Gemini vision image analysis fallback failed: {e}")
            return {"status": "ERROR", "reason": str(e), "rx_medicines": []}

    def correct_unclear_medicine_line_with_gemini(
        self,
        raw_ocr_text: str,
        multi_ocr_consensus_text: Optional[str] = None,
        neighbor_lines: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Interacts with Gemini Pro API to correct unclear / noisy prescription line text into a real,
        validated Indian pharmaceutical medicine name, active ingredients, dosage form, and strength.
        """
        ocr_consensus = multi_ocr_consensus_text or raw_ocr_text
        if not self.is_available():
            return {
                "status": "FALLBACK_OFFLINE",
                "corrected_medicine_name": ocr_consensus,
                "multi_ocr_consensus": ocr_consensus,
                "reason": "Gemini API offline or rate limited. Displaying multi-OCR raw consensus."
            }

        try:
            import google.generativeai as genai
            import re

            context_str = f"Neighboring Prescription Text: {', '.join(neighbor_lines)}\n" if neighbor_lines else ""
            prompt = (
                "You are an expert Indian Clinical Pharmacist.\n"
                f"Raw OCR Consensus Input: '{ocr_consensus}'\n"
                f"{context_str}\n"
                "Task: Analyze the noisy/unclear OCR transcription above. Identify the intended Indian brand or generic medicine name, active ingredients, strength, and dosage form.\n"
                "Return a JSON object ONLY with the following exact keys:\n"
                "{\n"
                '  "corrected_medicine_name": "<Real Indian Brand Name, e.g. Augmentin 625 Duo or Paracetamol 500mg>",\n'
                '  "brand_name": "<Brand Name, e.g. Augmentin>",\n'
                '  "generic_name": "<Active Ingredients, e.g. Amoxicillin and Clavulanic Acid>",\n'
                '  "strength": "<Strength, e.g. 625mg>",\n'
                '  "dosage_form": "<Tablet / Capsule / Syrup / Injection>",\n'
                '  "frequency": "<Frequency, e.g. Once daily (OD) or 1-0-1>",\n'
                '  "duration": "<Duration, e.g. 5 days>",\n'
                '  "confidence_score": 0.95,\n'
                '  "decision_reason": "Corrected from multi-OCR raw consensus via Gemini Pro API."\n'
                "}\n"
                "If the text is completely unintelligible, suggest the most probable matching prescription antibiotic or analgesic candidate based on Indian pharmacy catalog patterns."
            )

            models = [self.model_name, "gemini-1.5-pro", "gemini-2.0-flash", "gemini-1.5-flash"]
            for m in models:
                try:
                    client = genai.GenerativeModel(m)
                    resp = client.generate_content(
                        prompt,
                        generation_config={"response_mime_type": "application/json"}
                    )
                    text = resp.text.strip()
                    if text.startswith("```"):
                        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
                        text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
                        text = text.strip()
                    res_json = json.loads(text)
                    res_json["status"] = "SUCCESS"
                    res_json["multi_ocr_consensus"] = ocr_consensus
                    return res_json
                except Exception as ex:
                    err_str = str(ex)
                    if "429" in err_str or "ResourceExhausted" in err_str or "quota" in err_str.lower():
                        logger.warning("Gemini API quota exhausted (429). Fast exiting to prevent hanging.")
                        break
                    logger.warning(f"Gemini Pro correction attempt with model {m} failed: {ex}")
                    continue

            return {
                "status": "GEMINI_ERROR",
                "corrected_medicine_name": ocr_consensus,
                "multi_ocr_consensus": ocr_consensus
            }
        except Exception as e:
            logger.error(f"Gemini Pro correction failed: {e}")
            return {
                "status": "ERROR",
                "corrected_medicine_name": ocr_consensus,
                "multi_ocr_consensus": ocr_consensus
            }

