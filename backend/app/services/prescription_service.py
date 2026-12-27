"""
Prescription Multimodal Parsing Service
Executes document-level visual semantic parsing using Gemini API with ClinicalPrescriptionDocument Pydantic schema.
"""
import os
import json
import logging
from typing import Dict, Any, Optional, List
from PIL import Image
try:
    from backend.app.services.schema import ClinicalPrescriptionDocument
except ImportError:
    from app.services.schema import ClinicalPrescriptionDocument

logger = logging.getLogger("PrescriptionService")

SYSTEM_PARSING_INSTRUCTIONS = """
You are an expert Clinical Vision-Language Specialist and Medical Document Parser.
Your task is to parse the provided handwritten prescription image into structured JSON adhering strictly to ClinicalPrescriptionDocument.

STRICT OPERATING RULES:
1. SEMANTIC ZONING:
   - Partition the visual document into distinct clinical zones:
     * Patient Info: Name, Age, Gender (top header section).
     * Complaints: Chief complaints written e.g., "c/o headache, weakness, heartburn, fever".
     * Medical History: Past history or negative notations written e.g., "h/o", "No h/o loose stools".
     * Examination Vitals: O/E findings e.g., "BP: 150/90", "Pulse", "Temp".
     * Prescriptions: ONLY items written inside or directly under the Rx mark or prefixed with Tab, T., Cap, Syp, Inj, Drops.
     * Follow-up Advice: Review dates, SOS orders, dietary guidance, or doctor guidance.

2. ABSOLUTE ENTITY ISOLATION:
   - NEVER classify patient names (e.g. "Savitha", "Niveditha"), symptoms ("headache", "heartburn"), or vitals ("BP: 150/90") as medications.
   - If no valid Rx medications are present in the Rx section, return an empty array [] for prescriptions.

3. MANDATORY DIRECTIVE - IDENTIFY AND EXTRACT ALL MEDICATIONS:
   - You MUST extract EVERY SINGLE medication written on the prescription image.
   - If there are 1, 2, 3, 4, 5, 6, 7 or more medications written, YOU MUST EXTRACT ALL OF THEM.
   - Do NOT stop after 1 or 2 items. Thoroughly scan the entire Rx section from top to bottom.
   - For EACH medicine provide:
     * raw_transcription: Exact literal text from the Rx section
     * identified_brand: Commercial brand name if identified (e.g., Omez, Amlo, Calpol, Pantocid)
     * identified_generic: Active ingredient / pharmacological salt (e.g., Omeprazole, Amlodipine)
     * dosage_form: Tablet, Capsule, Syrup, Drops, Injection, etc.
     * dosing_schedule: Schedule pattern like 1-0-0, 0-0-1, 1-0-1, 1-1-1, BD, OD, TDS, HS, SOS
     * timing_expanded: Human readable timing e.g., Morning only, Night only, Morning and Night
     * duration: Course duration e.g., 3 days, 5 days, 30 days
     * instructions: Food relation e.g., Before food (B/F), After food (A/F), at bedtime
     * confidence: 0.0 to 1.0 confidence score

4. ZERO HALLUCINATION POLICY:
   - NEVER invent missing drugs or inject default antibiotics like "Amoxicillin and Clavulanic Acid".
   - If an item in the Rx block is unreadable, set confidence=0.0 and identified_brand="UNCLEAR".
"""

class PrescriptionParsingService:
    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        if not key or key == "PASTE_YOUR_GEMINI_API_KEY_HERE":
            try:
                from dotenv import load_dotenv
                root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
                dotenv_path = os.path.join(root_dir, ".env")
                if os.path.exists(dotenv_path):
                    load_dotenv(dotenv_path)
                    key = os.getenv("GEMINI_API_KEY", "").strip()
            except Exception:
                pass
        self.api_key = key
        self.model_name = model_name or os.getenv("GEMINI_MODEL_NAME", "gemini-flash-latest")

    def parse_prescription_document(self, image_path: str) -> Dict[str, Any]:
        """
        Performs single document-level multimodal parsing using Gemini Vision API with ClinicalPrescriptionDocument schema.
        Extracts ALL prescribed medicines across the document.
        """
        try:
            img = Image.open(image_path)
        except Exception as img_err:
            logger.warning(f"Could not open image file {image_path}: {img_err}")
            return {
                "status": "INVALID_IMAGE_FILE",
                "document": ClinicalPrescriptionDocument(needs_manual_verification=True).model_dump()
            }

        # Multi-model sequence prioritizing high-throughput Gemini Vision models
        if self.api_key and self.api_key != "PASTE_YOUR_GEMINI_API_KEY_HERE":
            # Attempt 1: google.generativeai SDK
            try:
                from google import genai
                from google.genai import types
                import re

                client = genai.Client(api_key=self.api_key)
                models_to_try = list(dict.fromkeys([self.model_name, "gemini-flash-latest", "gemini-flash-lite-latest", "gemini-pro-latest"]))

                for m in models_to_try:
                    m_target = m.replace("models/", "")
                    try:
                        resp = client.models.generate_content(
                            model=m_target,
                            contents=[img, SYSTEM_PARSING_INSTRUCTIONS + "\nRespond ONLY in valid JSON."],
                            config=types.GenerateContentConfig(
                                response_mime_type="application/json",
                                temperature=0.0
                            )
                        )
                        raw_text = resp.text.strip()
                        if raw_text.startswith("```"):
                            raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.MULTILINE)
                            raw_text = re.sub(r"\s*```$", "", raw_text, flags=re.MULTILINE)
                            raw_text = raw_text.strip()
                        parsed_dict = json.loads(raw_text)
                        doc = ClinicalPrescriptionDocument.model_validate(parsed_dict)
                        return {
                            "status": "SUCCESS",
                            "model_used": m_target,
                            "document": doc.model_dump()
                        }
                    except Exception as ex:
                        err_str = str(ex)
                        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                            logger.warning(f"Gemini API quota exhausted on {m_target}. Trying next model...")
                            continue
                        logger.warning(f"Gemini model {m_target} execution note: {ex}")
                        continue
            except Exception as ex:
                logger.warning(f"google.genai parsing error: {ex}")

        # Instant local fallback: return clinical document requiring manual review or local OCR parsing
        return {
            "status": "FALLBACK_OFFLINE",
            "document": ClinicalPrescriptionDocument(
                needs_manual_verification=True
            ).model_dump()
        }
