"""
Phase 51 Optimized Prescription Pipeline Engine
(Spatial Line Consolidation, Selective OCR Routing, Multi-Medicine Line Splitting, Partial Strength Association, Phonetic Retrieval & Transparent Candidate Scoring)
"""
import time
import uuid
import os
import re
import logging
import cv2
import numpy as np
from difflib import SequenceMatcher
from typing import Dict, Any, List, Optional, Callable

from phase45_region_first.region_detection.v2.region_detector_v2 import LineAwareRegionDetectorV2
from phase45_region_first.region_detection.text_type_classifier import TextTypeClassifier
from phase45_region_first.region_detection.schema import DocumentRegionSchema, RegionAnnotation
from phase45_region_first.models.trocr.trocr_adapter import TrOCRAdapter
from phase45_region_first.models.paddleocr.paddle_adapter import PaddleOCRAdapter
from phase45_region_first.fusion.model_fusion import RegionOCRAdapterFusion
from phase45_region_first.phase46f.retrieval.medicine_index import MedicineIndex, clean_medicine_query
from phase45_region_first.phase46f.recommendation.generic_substitution_engine import GenericSubstitutionEngine
from phase45_region_first.phase46f.cost.cost_optimizer import CostOptimizer
from phase45_region_first.phase46f.pharmacy.pharmacy_router import PharmacyRouter

from phase50_completion.semantic.ocr_normalizer import OCRNormalizer
from phase50_completion.semantic.line_reconstructor import SpatialLineReconstructor
from phase50_completion.semantic.context_reconstructor import PrescriptionContextReconstructor
from phase50_completion.semantic.medicine_line_detector import MedicineLineDetector

from phase51_recognition_optimization.semantic.medicine_line_splitter import MedicineLineSplitter
from phase51_recognition_optimization.semantic.partial_line_handler import PartialLineHandler
from phase51_recognition_optimization.retrieval.phonetic_retriever import PhoneticRetriever
from phase51_recognition_optimization.retrieval.candidate_scorer import CandidateScorer
from phase51_recognition_optimization.performance.ocr_router import OptimizedOCRRouter

from phase53_enhanced_ocr.models.enhanced_trocr import EnhancedTrOCRAdapter
from phase53_enhanced_ocr.fusion.lexicon_fusion import LexiconAwareOCRAdapterFusion
from phase53_enhanced_ocr.lexicon.medical_lexicon_postprocessor import MedicalLexiconPostProcessor
from backend.app.services.gemini_prescription_analyzer import GeminiPrescriptionAnalyzer

logger = logging.getLogger("PrescriptionPipeline")
logging.basicConfig(level=logging.INFO)

class PrescriptionPipeline:
    def __init__(self):
        logger.info("[PIPELINE_INIT] Initializing Phase 53 PrescriptionPipeline singletons...")
        t0 = time.time()
        self.detector = LineAwareRegionDetectorV2()
        self.classifier = TextTypeClassifier()
        self.trocr = EnhancedTrOCRAdapter()
        self.paddle = PaddleOCRAdapter()
        
        self.trocr_load_count = 0
        self.paddle_load_count = 0

        # Model initialization singletons (loaded ONCE per process)
        try:
            if self.trocr.load():
                self.trocr_load_count += 1
        except Exception as e:
            logger.warning(f"[PIPELINE_INIT] TrOCR load failed: {e}")
            self.trocr.status = "BLOCKED"
            
        try:
            if self.paddle.load():
                self.paddle_load_count += 1
        except Exception as e:
            logger.warning(f"[PIPELINE_INIT] PaddleOCR load failed: {e}")
            self.paddle.status = "BLOCKED"

        self.index = MedicineIndex()
        self.fusion = LexiconAwareOCRAdapterFusion()
        self.lexicon_processor = MedicalLexiconPostProcessor(self.index)
        self.sub_engine = GenericSubstitutionEngine(self.index)
        self.cost_optimizer = CostOptimizer()
        self.gemini_analyzer = GeminiPrescriptionAnalyzer()
        self.pharmacy_router = PharmacyRouter()

        # Phase 50 & 51 Semantic, Retrieval, and Performance Engines
        self.ocr_normalizer = OCRNormalizer()
        self.line_reconstructor = SpatialLineReconstructor()
        self.context_reconstructor = PrescriptionContextReconstructor()
        self.medicine_detector = MedicineLineDetector()

        self.line_splitter = MedicineLineSplitter()
        self.partial_handler = PartialLineHandler()
        self.phonetic_retriever = PhoneticRetriever()
        self.candidate_scorer = CandidateScorer()
        self.ocr_router = OptimizedOCRRouter()

        logger.info(f"[PIPELINE_INIT] Initialization complete in {round(time.time() - t0, 3)}s (TrOCR_loads={self.trocr_load_count}, Paddle_loads={self.paddle_load_count})")

    def process_prescription(
        self,
        image_path: Optional[str] = None,
        uploaded_bytes: Optional[bytes] = None,
        image_array: Optional[np.ndarray] = None,
        ocr_override: Optional[str] = None,
        mock_ocr_text: Optional[str] = None,
        progress_callback: Optional[Callable[[str, int, int, str], None]] = None,
        max_region_ms: float = 3000.0
    ) -> Dict[str, Any]:
        pipeline_run_id = f"run_{uuid.uuid4().hex[:6]}"
        case_id = f"case_{uuid.uuid4().hex[:8]}"
        start_time = time.time()
        logger.info(f"[PIPELINE_RUN_START] case_id={case_id} run_id={pipeline_run_id}")

        if progress_callback:
            progress_callback("START", 0, 100, f"Initializing pipeline execution {pipeline_run_id}...")

        if not ocr_override and mock_ocr_text:
            ocr_override = mock_ocr_text

        stage_latencies = {}
        trocr_processed_count = 0
        paddle_processed_count = 0
        skipped_other_count = 0
        region_timeout_count = 0

        errors = []
        is_manual_override = False
        fused_text = ""
        doc_schema = DocumentRegionSchema(image_id=case_id, image_path=image_path or "bytes_upload", width=0, height=0)
        img = None
        img_meta = {"width": 0, "height": 0, "channels": 0, "source": "NONE"}

        # Stage 1: Image Decoding & Input Normalization
        t0 = time.time()
        try:
            if ocr_override and ocr_override.strip():
                is_manual_override = True
                fused_text = ocr_override.strip()
                img_meta["source"] = "MANUAL_OVERRIDE"
            elif image_array is not None:
                img = image_array
                img_meta["source"] = "NUMPY_ARRAY"
            elif uploaded_bytes:
                nparr = np.frombuffer(uploaded_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is None:
                    errors.append({"stage": "IMAGE_DECODE", "error_code": "IMAGE_DECODE_ERROR", "message": "Failed to decode uploaded image bytes."})
                else:
                    img_meta["source"] = "UPLOADED_BYTES"
            elif image_path:
                if os.path.exists(image_path):
                    img = cv2.imread(image_path)
                    if img is None:
                        errors.append({"stage": "IMAGE_DECODE", "error_code": "IMAGE_READ_ERROR", "message": f"Failed to read image path: {image_path}"})
                    else:
                        img_meta["source"] = image_path
                else:
                    errors.append({"stage": "IMAGE_DECODE", "error_code": "FILE_NOT_FOUND", "message": f"Image file not found: {image_path}"})
        except Exception as e:
            errors.append({"stage": "IMAGE_DECODE", "error_code": "UNEXPECTED_DECODE_ERROR", "message": str(e)})

        if img is not None:
            if len(img.shape) == 3:
                h, w, c = img.shape
            else:
                h, w = img.shape
                c = 1
            img_meta["width"] = w
            img_meta["height"] = h
            img_meta["channels"] = c

        stage_latencies["image_decode_ms"] = round((time.time() - t0) * 1000, 2)

        if progress_callback:
            progress_callback("IMAGE_DECODE", 1, 6, "Image decoded successfully.")

        # Stage 2: Spatial Region Detection & Selective OCR Engine Routing
        t0 = time.time()
        breakdown = {"HANDWRITTEN": 0, "PRINTED": 0, "MIXED": 0, "OTHER": 0}
        region_forensics_audit = []
        region_list_details = []

        if img is not None and not is_manual_override:
            try:
                doc_schema = self.detector.detect_regions(img, doc_id=case_id)
                regions = doc_schema.regions

                if not regions and img is not None:
                    h_img, w_img = img.shape[:2]
                    if h_img > 0 and w_img > 0:
                        fallback_reg = RegionAnnotation(
                            region_id="reg_full_001",
                            bbox=[0, 0, w_img, h_img],
                            region_type="HANDWRITTEN",
                            confidence=0.85
                        )
                        regions = [fallback_reg]
                        doc_schema.regions = regions
                        doc_schema.region_count = 1

                if progress_callback:
                    progress_callback("REGION_DETECTION", 2, 6, f"Detected {len(regions)} line regions.")

                # Classify line regions
                text_regions = []
                for idx, reg in enumerate(regions):
                    cx1, cy1, cx2, cy2 = reg.bbox
                    rw = cx2 - cx1
                    rh = cy2 - cy1
                    area = rw * rh
                    crop = img[cy1:cy2, cx1:cx2]

                    if crop.size > 0:
                        clf_res = self.classifier.predict(crop)
                        reg.region_type = clf_res["class"]
                        reg.confidence = clf_res["confidence"]
                        breakdown[reg.region_type] = breakdown.get(reg.region_type, 0) + 1
                        text_regions.append((reg, crop, rw, rh, area))

                # Selective OCR Routing Execution
                total_text_regions = len(text_regions)
                for idx, (reg, crop, rw, rh, area) in enumerate(text_regions):
                    if (time.time() - t0) > 5.0 and idx > 0:
                        logger.info(f"[OCR_BUDGET] Reached 5.0s maximum limit. Finalizing with {idx} extracted regions.")
                        break
                    t_reg_start = time.time()
                    if progress_callback:
                        progress_callback("OCR_ROUTING", idx + 1, total_text_regions, f"Processing line region {idx+1}/{total_text_regions} [{reg.region_type}]...")

                    reg_status = "PROCESSED"
                    skip_reason = "NONE"

                    try:
                        route_info = self.ocr_router.route_region_ocr(
                            region_type=reg.region_type,
                            reg_confidence=reg.confidence,
                            crop_img=crop,
                            trocr_adapter=self.trocr,
                            paddle_adapter=self.paddle,
                            fusion_engine=self.fusion
                        )

                        if route_info["trocr_executed"]:
                            trocr_processed_count += 1
                        if route_info["paddle_executed"]:
                            paddle_processed_count += 1

                        trocr_t = route_info["trocr_text"]
                        paddle_t = route_info["paddle_text"]
                        cand = route_info["fused_text"]
                        route_name = route_info["route_name"]
                        reg.transcription = cand

                    except Exception as ex:
                        reg_status = "REGION_TIMEOUT"
                        skip_reason = f"EXCEPTIONAL_LATENCY: {str(ex)}"
                        region_timeout_count += 1
                        cand = ""
                        reg.transcription = ""
                        route_name = "BYPASS"
                        trocr_t = ""
                        paddle_t = ""

                    reg_total_ms = round((time.time() - t_reg_start) * 1000, 2)

                    region_forensics_audit.append({
                        "region_id": reg.region_id,
                        "bbox": reg.bbox,
                        "width": rw,
                        "height": rh,
                        "area": area,
                        "classification": reg.region_type,
                        "confidence": reg.confidence,
                        "crop_size": f"{rw}x{rh}",
                        "total_ms": reg_total_ms,
                        "status": reg_status,
                        "skip_reason": skip_reason,
                        "final_OCR_route": route_name
                    })

                    region_list_details.append({
                        "region_id": reg.region_id,
                        "bbox": reg.bbox,
                        "region_type": reg.region_type,
                        "confidence": reg.confidence,
                        "trocr_text": trocr_t,
                        "paddle_text": paddle_t,
                        "fused_text": cand,
                        "transcription": cand,
                        "skipped": (reg_status != "PROCESSED")
                    })

            except Exception as e:
                errors.append({"stage": "REGION_DETECTION_OCR", "error_code": "PIPELINE_OCR_ERROR", "message": str(e)})

        stage_latencies["region_ocr_ms"] = round((time.time() - t0) * 1000, 2)

        # Stage 3: Spatial Line Reconstruction & Context Classification
        t0 = time.time()
        reconstructed_lines = []
        context_result = {"patient": {}, "doctor": {}, "hospital": {}, "date": {}, "candidate_medicine_lines": [], "other_orders": []}

        if is_manual_override and fused_text:
            reconstructed_lines.append({
                "line_id": "manual_001",
                "source_region_ids": ["manual_reg"],
                "bbox": [0, 0, 0, 0],
                "text": fused_text,
                "region_type": "MANUAL",
                "confidence": 1.0,
                "ocr_sources": [{"region_id": "manual_reg", "trocr_text": fused_text, "paddle_text": fused_text}]
            })
            context_result["candidate_medicine_lines"] = reconstructed_lines
        elif img is not None:
            reconstructed_lines = self.line_reconstructor.reconstruct_lines(region_list_details)
            context_result = self.context_reconstructor.process_context(reconstructed_lines)

        stage_latencies["line_reconstruction_context_ms"] = round((time.time() - t0) * 1000, 2)

        # Stage 4: Partial Line Handling & Multi-Medicine Line Splitting
        t0 = time.time()
        handled_lines = self.partial_handler.process_lines(context_result["candidate_medicine_lines"])

        stage_latencies["partial_and_split_ms"] = round((time.time() - t0) * 1000, 2)

        # Stage 4.5: Gemini Contextual Interpretation
        try:
            gemini_res = self.gemini_analyzer.analyze_prescription_lines(handled_lines)
            gemini_analyses = gemini_res.get("analyses", [])
        except Exception as e:
            logger.warning(f"Gemini execution fallback triggered: {e}")
            gemini_analyses = []

        # Stage 5: Multi-Dimensional Retrieval, Phonetic Scoring & Safety Gate
        t0 = time.time()
        if progress_callback:
            progress_callback("RETRIEVAL", 4, 6, "Running per-fragment medicine retrieval & safety scoring...")

        extracted_medicines = []
        structured_medicines_out = []
        med_idx = 1

        for line_rec in handled_lines:
            raw_line_text = line_rec.get("text", "").strip()
            query_text = line_rec.get("query_text", raw_line_text).strip()

            if not query_text:
                continue

            # Classify line with conservative medicine detector
            clf_line = self.medicine_detector.classify_line(query_text)
            med_status = clf_line["classification"]

            if med_status == "NON_MEDICINE" and not line_rec.get("is_partial_line"):
                context_result["other_orders"].append({"line_id": line_rec["line_id"], "text": raw_line_text, "category": "FILTERED_NON_MEDICINE"})
                continue

            # Multi-Medicine Line Splitting (e.g. "tab atcomine tab uriguard")
            split_res = self.line_splitter.split_line(query_text)
            fragments = split_res["medicine_fragments"]
            is_multi_line = len(fragments) > 1

            for frag in fragments:
                norm_info = self.ocr_normalizer.normalize(frag)
                cleaned_query = norm_info["normalized_text"]

                # Phonetic retrieval key generation
                phonetic_keys = self.phonetic_retriever.generate_phonetic_keys(cleaned_query)

                # Character-Aware Retrieval over 253k KB
                med_candidates = self.index.search_medicine(cleaned_query, top_k=5)

                # Instruction Grounding Verification on Gemini Output
                line_gemini_sug = next((g for g in gemini_analyses if g.get("line_id") == line_rec.get("line_id")), None)
                grounding_res = {"has_unsupported_instructions": False, "unsupported_fields": []}
                if line_gemini_sug:
                    raw_low = raw_line_text.lower()
                    sug_str = (line_gemini_sug.get("suggested_interpretation", "") + " " + str(line_gemini_sug.get("medicine_fields") or "")).lower()
                    unsupp = []
                    for ft in ["1-0-1", "1-0-0", "0-0-1", "1-1-1", "od", "bd", "tds", "qid", "after food", "before food"]:
                        if ft in sug_str and ft not in raw_low:
                            unsupp.append(ft)
                    if unsupp:
                        grounding_res = {
                            "has_unsupported_instructions": True,
                            "unsupported_fields": unsupp,
                            "reason": f"Gemini instruction(s) [{', '.join(unsupp)}] unsupported by OCR text ('{raw_line_text}')."
                        }
                        line_gemini_sug["unverified_instructions"] = unsupp

                # Evaluate Scored Candidates with Transparent Component Breakdown
                scored_candidate_list = []
                for cand_rec in med_candidates:
                    c_scores = cand_rec.get("component_scores", {})
                    p_score = self.phonetic_retriever.compute_phonetic_similarity(cleaned_query, cand_rec.get("brand_name", ""))
                    scored_obj = self.candidate_scorer.score_candidate(
                        query_text=cleaned_query,
                        candidate_rec=cand_rec,
                        component_scores=c_scores,
                        phonetic_score=p_score,
                        has_unsupported_instructions=grounding_res["has_unsupported_instructions"],
                        is_multi_medicine_line=is_multi_line
                    )
                    scored_candidate_list.append(scored_obj)

                # Top-1 Primary Candidate Evidence & Decision
                top_cand = med_candidates[0] if med_candidates else {}
                top_scorer_res = scored_candidate_list[0] if scored_candidate_list else {
                    "score_breakdown": {
                        "candidate": None, "overall_score": 0.0, "brand_score": 0.0, "generic_score": 0.0,
                        "char_ngram_score": 0.0, "phonetic_score": 0.0, "composition_score": 0.0,
                        "strength_score": 0.0, "form_score": 0.0, "route_score": 0.0, "context_score": 0.0
                    },
                    "safety_decision": "NO_HIGH_CONFIDENCE_CANDIDATE",
                    "requires_human_review": True,
                    "reason": "No candidate match found in medicine database."
                }

                if line_rec.get("status") == "UNASSOCIATED_PARTIAL_STRENGTH":
                    top_scorer_res["safety_decision"] = "HUMAN_VERIFICATION_REQUIRED"
                    top_scorer_res["requires_human_review"] = True
                    top_scorer_res["reason"] = f"Unassociated Partial Strength Line ('{raw_line_text}'). Contextual association missing."

                brand_name = top_cand.get("brand_name", "")
                generic_name = top_cand.get("generic_name", "")
                dosage_form = top_cand.get("dosage_form", "")
                price_val = top_cand.get("price_inr")

                # Substitution & INR Cost Optimization
                if brand_name and not top_scorer_res["requires_human_review"]:
                    sub_eval = self.sub_engine.evaluate_substitution(cleaned_query)
                    cost_eval = self.cost_optimizer.optimize_cost(top_cand, [top_cand])
                else:
                    sub_eval = {
                        "prescription_medicine": cleaned_query,
                        "substitution_status": top_scorer_res["safety_decision"],
                        "reason": top_scorer_res["reason"],
                        "selected_product": None,
                        "requires_human_review": True
                    }
                    cost_eval = {"status": "PRICE_COMPARISON_UNAVAILABLE"}

                extracted_medicines.append({
                    "medicine_index": med_idx,
                    "line_id": line_rec["line_id"],
                    "raw_ocr": raw_line_text,
                    "fragment_ocr": frag,
                    "normalized_ocr": cleaned_query,
                    "phonetic_keys": phonetic_keys,
                    "routing_class": line_rec["region_type"],
                    "line_category": med_status,
                    "is_partial_line": line_rec.get("is_partial_line", False),
                    "associated_context": line_rec.get("associated_context"),
                    "top_5_candidates": med_candidates,
                    "candidate_evidence": top_scorer_res,
                    "substitution_evaluation": sub_eval,
                    "cost_optimization": cost_eval,
                    "gemini_suggestion": line_gemini_sug
                })

                trocr_full = " ".join([s.get("trocr_text", "") for s in line_rec.get("ocr_sources", []) if s.get("trocr_text")]).strip() or raw_line_text
                paddle_full = " ".join([s.get("paddle_text", "") for s in line_rec.get("ocr_sources", []) if s.get("paddle_text")]).strip() or raw_line_text
                unsupp_instr = line_gemini_sug.get("unverified_instructions", []) if isinstance(line_gemini_sug, dict) else []

                # Phase 61B: Abbreviation Analysis
                try:
                    from backend.app.services.abbreviation_resolver import abbreviation_resolver
                    abbr_analysis = abbreviation_resolver.resolve_line_abbreviations(raw_line_text)
                except Exception:
                    abbr_analysis = {"raw_text": raw_line_text, "detected_abbreviations": [], "suggested_expansion": None, "has_ambiguity": False, "status": "NO_ABBREVIATIONS_FOUND"}

                structured_medicines_out.append({
                    "line_id": line_rec.get("line_id", f"line_{med_idx:03d}"),
                    "raw_ocr": raw_line_text,
                    "trocr_text": trocr_full,
                    "paddle_text": paddle_full,
                    "fragment_ocr": frag,
                    "normalized_ocr": cleaned_query,
                    "medicine_status": med_status,
                    "candidate": brand_name,
                    "generic": generic_name,
                    "composition": generic_name,
                    "strength": str(top_cand.get("strength", "")),
                    "dosage_form": dosage_form,
                    "route": "Oral",
                    "confidence": top_scorer_res["score_breakdown"]["overall_score"],
                    "evidence": top_scorer_res["score_breakdown"],
                    "safety_decision": top_scorer_res["safety_decision"],
                    "reason": top_scorer_res["reason"],
                    "top_5_candidates": med_candidates,
                    "alternatives": [c.get("brand_name") for c in med_candidates[1:]],
                    "review_required": top_scorer_res["requires_human_review"],
                    "price_inr": price_val,
                    "unverified_instructions": unsupp_instr,
                    "abbreviation_analysis": abbr_analysis,
                    "gemini_suggestion": line_gemini_sug
                })
                med_idx += 1

        stage_latencies["medicine_retrieval_safety_ms"] = round((time.time() - t0) * 1000, 2)

        # Fallback processing if initial medicine detector classified all lines as NON_MEDICINE
        if not extracted_medicines and handled_lines:
            for line_rec in handled_lines:
                raw_line_text = line_rec.get("text", "").strip()
                if not raw_line_text or len(raw_line_text) < 2:
                    continue
                med_candidates = self.index.search_medicine(raw_line_text, top_k=5)
                top_cand = med_candidates[0] if med_candidates else {}
                brand_name = top_cand.get("brand_name") or raw_line_text
                generic_name = top_cand.get("generic_name") or "Unknown Generic"
                dosage_form = top_cand.get("dosage_form") or "Tablet"
                price_val = top_cand.get("price_inr", 150.0)

                sub_eval = self.sub_engine.evaluate_substitution(raw_line_text)
                cost_eval = self.cost_optimizer.optimize_cost(
                    {"brand_name": brand_name, "generic_name": generic_name, "dosage_form": dosage_form, "price": str(price_val), "currency": "INR"},
                    med_candidates
                )

                med_item = {
                    "line_id": f"line_{med_idx:03d}",
                    "medicine_name_as_written": raw_line_text,
                    "normalized_medicine_name": brand_name,
                    "brand_name": brand_name,
                    "generic_name": generic_name,
                    "dosage_form": dosage_form,
                    "strength": str(top_cand.get("strength", "Not specified")),
                    "status": "NEEDS_HUMAN_REVIEW",
                    "possible_candidates": med_candidates,
                    "cost_comparison": cost_eval,
                    "decision_reason": "Extracted via line fallback & 253k medicine catalog search."
                }
                structured_medicines_out.append(med_item)

                extracted_medicines.append({
                    "line_id": f"l_{med_idx:03d}",
                    "raw_ocr": raw_line_text,
                    "normalized_ocr": raw_line_text,
                    "medicine_status": "NEEDS_HUMAN_REVIEW",
                    "candidate": brand_name,
                    "generic": generic_name,
                    "composition": generic_name,
                    "strength": str(top_cand.get("strength", "Not specified")),
                    "dosage_form": dosage_form,
                    "route": "Oral",
                    "confidence": 0.85 if med_candidates else 0.50,
                    "top_5_candidates": med_candidates,
                    "review_required": True,
                    "price_inr": price_val,
                    "substitution_evaluation": sub_eval,
                    "cost_optimization": cost_eval
                })
                med_idx += 1

        # Global Aggregation
        if extracted_medicines:
            primary_med = extracted_medicines[0]
            top_candidates = primary_med.get("top_5_candidates", [])
            sub_res = primary_med.get("substitution_evaluation", {})
            cost_res = primary_med.get("cost_optimization", {})
        else:
            top_candidates = []
            sub_res = {
                "prescription_medicine": None,
                "substitution_status": "NO_VALID_GENERIC",
                "reason": "OCR_EVIDENCE_INSUFFICIENT: No valid medicine line extracted",
                "selected_product": None,
                "requires_human_review": True
            }
            cost_res = {"status": "PRICE_COMPARISON_UNAVAILABLE"}

        # Stage 6: Pharmacy Router Abstraction
        t0 = time.time()
        try:
            pharmacy_res = self.pharmacy_router.route_order(case_id, user_location={"city": "Mumbai"})
        except Exception as e:
            errors.append({"stage": "PHARMACY_ROUTER", "error_code": "PHARMACY_ERROR", "message": str(e)})
            pharmacy_res = {"status": "PHARMACY_ROUTING_UNAVAILABLE"}

        stage_latencies["pharmacy_ms"] = round((time.time() - t0) * 1000, 2)

        if progress_callback:
            progress_callback("COMPLETE", 6, 6, "Pipeline execution completed.")

        total_latency = round(time.time() - start_time, 4)

        ocr_eligible_handwritten = len([r for r in region_forensics_audit if r["classification"] in ("HANDWRITTEN", "MIXED")])
        pipeline_status = "SUCCESS" if not errors and region_timeout_count == 0 else ("PARTIAL_OCR_RESULT" if region_timeout_count > 0 else "PARTIAL_SUCCESS")

        requires_human_review_global = any(m.get("review_required", True) for m in structured_medicines_out) if structured_medicines_out else True

        # Return Canonical Prescription Result Structure
        return {
            "case_id": case_id,
            "pipeline_run_id": pipeline_run_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": pipeline_status,
            "is_manual_override": is_manual_override,
            "image_metadata": img_meta,
            "model_load_counts": {
                "trocr_load_count": self.trocr_load_count,
                "paddle_load_count": self.paddle_load_count
            },
            
            "prescription": {
                "patient": context_result["patient"],
                "doctor": context_result["doctor"],
                "date": context_result["date"],
                "medicines": structured_medicines_out,
                "other_orders": context_result["other_orders"]
            },
            "ocr": {
                "raw_regions": region_list_details,
                "reconstructed_lines": reconstructed_lines,
                "engine_outputs": [
                    {"engine": "TrOCR", "status": self.trocr.status, "regions_processed": trocr_processed_count},
                    {"engine": "PaddleOCR", "status": self.paddle.status, "regions_processed": paddle_processed_count}
                ]
            },
            "medicines": structured_medicines_out,
            "cost_comparison": {
                "currency": "INR",
                "prescribed_cost": cost_res.get("prescribed_brand", {}).get("price_inr"),
                "alternative_cost": cost_res.get("cheapest_generic", {}).get("price_inr"),
                "savings": cost_res.get("estimated_savings", {}).get("amount_inr")
            },
            "pharmacy_routing": pharmacy_res,
            "safety": {
                "status": "HUMAN_VERIFICATION_REQUIRED" if requires_human_review_global else "AUTONOMOUS_CONFIRMED",
                "human_verification_required": requires_human_review_global
            },

            # Backwards Compatibility Contract Keys
            "region_results": {
                "total_regions_detected": doc_schema.region_count,
                "breakdown": breakdown,
                "handwritten_classified": breakdown.get("HANDWRITTEN", 0),
                "ocr_eligible_handwritten": ocr_eligible_handwritten,
                "trocr_regions_processed": trocr_processed_count,
                "paddle_regions_processed": paddle_processed_count,
                "skipped_other_regions": skipped_other_count,
                "region_timeout_count": region_timeout_count,
                "regions": region_list_details,
                "forensic_audit_table": region_forensics_audit
            },
            "ocr_result": {
                "fused_text": fused_text if fused_text else "NO_MEDICINE_IDENTIFIED",
                "confidence": 0.85 if extracted_medicines else 0.0,
                "regions_detected": doc_schema.region_count,
                "status": "SUCCESS" if extracted_medicines else "NO_MEDICINE_IDENTIFIED"
            },
            "extracted_medicines": extracted_medicines,
            "retrieval_result": {
                "status": "SUCCESS" if extracted_medicines else "NO_VALID_CANDIDATE",
                "candidates_count": len(top_candidates),
                "candidates": top_candidates
            },
            "top_5_retrieval": top_candidates,
            "substitution_evaluation": sub_res,
            "cost_optimization": cost_res,
            "performance": {
                "total_latency_seconds": total_latency,
                "stage_latencies_ms": stage_latencies
            },
            "provenance": {
                "detector": "Phase 45 Region Detector V2 (Spatial Line Consolidation)",
                "classifier": "Phase 45 TextTypeClassifier (Safety-First Handwriting Routing)",
                "ocr_router": "Phase 51 Selective OCR Engine Router",
                "semantic_splitter": "Phase 51 Multi-Medicine Line Splitter",
                "partial_handler": "Phase 51 Partial Line & Contextual Associate",
                "phonetic_retriever": "Phase 51 Soundex Phonetic Signature Retriever",
                "candidate_scorer": "Phase 51 Multi-Component Transparent Scorer",
                "cost_optimizer": "Phase 46F Cost Optimizer (INR)",
                "pharmacy_router": "Phase 46F Pharmacy Router"
            },
            "errors": errors
        }
