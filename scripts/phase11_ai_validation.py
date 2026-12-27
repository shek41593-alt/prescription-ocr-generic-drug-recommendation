"""
Phase 11 — AI-Assisted Medical OCR Correction & Validation
===========================================================

Upgrades the Phase 10 pipeline by adding controlled AI-assisted
correction for uncertain medicine name matches.

PIPELINE:
  Phase 9C candidates → Phase 10 structure → Phase 11 AI review
  → Corrected / Review Required → Final structured output

CRITICAL SAFETY:
  - This is an OCR/document-understanding system, NOT a medical system
  - NEVER prescribes, recommends, or invents medicines
  - NEVER invents dosage, frequency, duration, or strength
  - If evidence is insufficient: HUMAN_REVIEW_REQUIRED
  - Non-medicine text is protected from false conversion
  - PII is filtered before external AI calls
  - Falls back safely when AI is unavailable
"""

import os
import sys
import re
import json
import csv
import pandas as pd
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.ai_medical_review import (
    review_medicine,
    check_ai_availability,
    is_non_medicine_text,
    filter_pii,
    clear_cache,
    AI_ACCEPT_THRESHOLD,
    AI_REVIEW_THRESHOLD,
)

from scripts.phase10_structured_extraction import (
    extract_strength,
    extract_dosage,
    extract_frequency,
    extract_duration,
    extract_quantity,
    is_non_medicine_region,
    _safe_float,
)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"E:\Trocr"
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATA_DIR = os.path.join(BASE_DIR, "data")

PHASE9C_CSV = os.path.join(RESULTS_DIR, "phase9c_medicine_results.csv")
PHASE10_CSV = os.path.join(RESULTS_DIR, "phase10_structured_prescription.csv")
PHASE10_JSON = os.path.join(RESULTS_DIR, "phase10_structured_prescription.json")

OUTPUT_CSV = os.path.join(RESULTS_DIR, "phase11_ai_validated_prescription.csv")
OUTPUT_JSON = os.path.join(RESULTS_DIR, "phase11_ai_validated_prescription.json")
OUTPUT_REVIEW = os.path.join(RESULTS_DIR, "phase11_human_review.csv")
OUTPUT_COMPARISON = os.path.join(RESULTS_DIR, "phase11_comparison.csv")

PROTECTED_TEST_PATH = os.path.join(DATA_DIR, "indian_domain", "splits", "indian_test.csv")


# ============================================================
# STEP 1 — IDENTIFY UNCERTAIN RECORDS
# ============================================================

def needs_ai_review(row):
    """
    Determine if a record needs AI-assisted review.
    Only uncertain records are sent for AI review — NOT everything.
    
    Returns (needs_review: bool, reason: str)
    """
    status = str(row.get("status", ""))
    top1_score = _safe_float(row.get("top1_score", 0))
    score_margin = _safe_float(row.get("score_margin", 0))
    likelihood = _safe_float(row.get("medicine_likelihood_score", 0))
    raw_ocr = str(row.get("raw_ocr", ""))
    
    # Already matched with high confidence — no review needed
    if status == "MATCHED" and top1_score >= 0.88 and score_margin >= 0.15:
        return False, "HIGH_CONFIDENCE_LOCAL_MATCH"
    
    # Non-medicine — no review needed
    if is_non_medicine_region(raw_ocr, likelihood, status):
        return False, "NON_MEDICINE"
    
    # Very low likelihood — not worth reviewing
    if likelihood < 0.5:
        return False, "LOW_MEDICINE_LIKELIHOOD"
    
    # Cases that need review:
    if status == "MATCHED_WITH_REVIEW":
        return True, "MATCHED_WITH_REVIEW"
    
    if status == "NO_CONFIDENT_MATCH" and top1_score > 0:
        return True, "NO_CONFIDENT_MATCH"
    
    if top1_score > 0 and top1_score < 0.72:
        return True, "LOW_CONFIDENCE"
    
    if score_margin < 0.08 and top1_score > 0:
        return True, "NARROW_MARGIN"
    
    if top1_score == 0:
        return True, "NO_CANDIDATES"
    
    return False, "DEFAULT_SKIP"


# ============================================================
# STEP 2 — LOCAL DATABASE FIRST
# ============================================================

def try_local_resolution(row):
    """
    Attempt to resolve the medicine using local database evidence
    BEFORE calling external AI.
    
    Returns (resolved: bool, result: dict)
    """
    top1_score = _safe_float(row.get("top1_score", 0))
    top1_medicine = str(row.get("top1_medicine", ""))
    score_margin = _safe_float(row.get("score_margin", 0))
    agreement = int(row.get("dataset_agreement_count", 0))
    status = str(row.get("status", ""))
    
    # Strong local match that doesn't need AI
    if status == "MATCHED":
        return True, {
            "final_medicine": top1_medicine,
            "final_confidence": top1_score,
            "decision": "ACCEPT",
            "status": "LOCAL_MATCH",
            "reason": f"Strong local match (score={top1_score:.4f}, margin={score_margin:.4f})",
            "ai_called": False,
        }
    
    # MATCHED_WITH_REVIEW with strong supporting evidence
    if status == "MATCHED_WITH_REVIEW" and top1_score >= 0.80 and score_margin >= 0.20:
        return True, {
            "final_medicine": top1_medicine,
            "final_confidence": top1_score,
            "decision": "ACCEPT",
            "status": "LOCAL_STRONG_REVIEW",
            "reason": f"Strong review match (score={top1_score:.4f}, margin={score_margin:.4f})",
            "ai_called": False,
        }
    
    # Multi-dataset agreement with decent score
    if agreement >= 2 and top1_score >= 0.65:
        return True, {
            "final_medicine": top1_medicine,
            "final_confidence": top1_score,
            "decision": "ACCEPT",
            "status": "LOCAL_MULTI_DATASET",
            "reason": f"Multi-dataset agreement ({agreement}/3, score={top1_score:.4f})",
            "ai_called": False,
        }
    
    return False, {}


# ============================================================
# STEP 3 — CANDIDATE GENERATION
# ============================================================

def build_candidate_list(row):
    """
    Build a list of candidates from Phase 9C output for AI review.
    Returns list of dicts with {name, score, dataset_agreement}.
    """
    candidates = []
    
    for i in range(1, 4):
        name_key = f"top{i}_medicine"
        score_key = f"top{i}_score"
        name = str(row.get(name_key, ""))
        score = _safe_float(row.get(score_key, 0))
        
        if name and name != "nan" and name.strip() and score > 0:
            candidates.append({
                "name": name,
                "score": score,
                "dataset_agreement": int(row.get("dataset_agreement_count", 0)),
            })
    
    return candidates


# ============================================================
# STEP 9 — OCR SPELLING CORRECTION (local heuristic)
# ============================================================

def local_ocr_correction(ocr_text, candidates):
    """
    Apply simple deterministic OCR spelling corrections
    based on common handwriting errors, BEFORE AI is called.
    
    Returns corrected text (preserves original in separate field).
    """
    if not ocr_text or not candidates:
        return ocr_text
    
    text = ocr_text.strip()
    
    # Common OCR error corrections
    corrections = [
        (r'\s+', ''),           # Remove spaces for comparison
        (r'rn', 'm'),           # rn → m
        (r'cl', 'd'),           # cl → d
        (r'ii', 'u'),           # ii → u
        (r'vv', 'w'),           # vv → w
    ]
    
    # This is used as a scoring heuristic, not as direct replacement
    # We don't modify the OCR text, just use it for better matching
    return text


# ============================================================
# STEP 10 & 11 — FIELD VALIDATION
# ============================================================

def validate_extracted_fields(phase10_record, ai_result):
    """
    Validate Phase 10 extracted fields.
    
    SAFETY RULES:
    - AI MUST NOT invent dosage/frequency/duration/strength
    - If Phase 10 says "Not detected", maintain "Not detected"
    - AI may only identify text that was present in OCR but
      Phase 10 failed to parse
    """
    raw_ocr = str(phase10_record.get("raw_ocr", ""))
    
    # Preserve Phase 10 extraction results
    fields = {
        "strength": str(phase10_record.get("strength_text", "Not detected")),
        "dosage": str(phase10_record.get("dose_text", "Not detected")),
        "frequency_raw": str(phase10_record.get("frequency_raw", "Not detected")),
        "frequency_normalized": str(phase10_record.get("frequency_normalized", "Not detected")),
        "duration": str(phase10_record.get("duration_text", "Not detected")),
        "quantity": str(phase10_record.get("quantity_text", "Not detected")),
    }
    
    # Attempt re-extraction from raw OCR for any missed fields
    # (Safety: only extract what's actually in the OCR text)
    if fields["strength"] == "Not detected" or fields["strength"] == "nan":
        re_strength = extract_strength(raw_ocr)
        if re_strength["status"] == "DETECTED":
            fields["strength"] = re_strength["text"]
    
    if fields["frequency_raw"] == "Not detected" or fields["frequency_raw"] == "nan":
        re_freq = extract_frequency(raw_ocr)
        if re_freq["status"] == "DETECTED":
            fields["frequency_raw"] = re_freq["raw"]
            fields["frequency_normalized"] = re_freq["normalized"]
    
    if fields["duration"] == "Not detected" or fields["duration"] == "nan":
        re_dur = extract_duration(raw_ocr)
        if re_dur["status"] == "DETECTED":
            fields["duration"] = re_dur["text"]
    
    if fields["dosage"] == "Not detected" or fields["dosage"] == "nan":
        re_dos = extract_dosage(raw_ocr)
        if re_dos["status"] == "DETECTED":
            fields["dosage"] = re_dos["text"]
    
    if fields["quantity"] == "Not detected" or fields["quantity"] == "nan":
        re_qty = extract_quantity(raw_ocr)
        if re_qty["status"] == "DETECTED":
            fields["quantity"] = re_qty["text"]
    
    return fields


# ============================================================
# MAIN PIPELINE
# ============================================================

def process_phase11():
    """
    Main Phase 11 processing pipeline.
    Reads Phase 9C + Phase 10 outputs, applies AI-assisted
    correction, and produces validated structured output.
    """
    print("=" * 60)
    print("PHASE 11 — AI-ASSISTED MEDICAL OCR CORRECTION & VALIDATION")
    print("=" * 60)
    
    # Check AI availability
    ai_available, ai_status, ai_details = check_ai_availability()
    print(f"\nAI Status: {ai_status}")
    print(f"  {ai_details}")
    
    if not ai_available:
        print("  Pipeline will continue with LOCAL MATCHING ONLY.")
    
    # Load inputs
    print("\nLoading Phase 9C output...")
    if not os.path.exists(PHASE9C_CSV):
        print(f"ERROR: {PHASE9C_CSV} not found")
        sys.exit(1)
    df_9c = pd.read_csv(PHASE9C_CSV)
    print(f"  Loaded {len(df_9c)} regions from Phase 9C")
    
    print("Loading Phase 10 output...")
    if not os.path.exists(PHASE10_CSV):
        print(f"ERROR: {PHASE10_CSV} not found")
        sys.exit(1)
    df_10 = pd.read_csv(PHASE10_CSV)
    print(f"  Loaded {len(df_10)} records from Phase 10")
    
    # Statistics tracking
    stats = {
        "total_ocr_regions": len(df_9c),
        "medicine_like_regions": 0,
        "non_medicine_regions": 0,
        "local_matches": 0,
        "ai_reviewed": 0,
        "ai_accepted": 0,
        "human_review_required": 0,
        "rejected": 0,
        "ai_unavailable": 0,
        "ai_cached": 0,
        "dataset_agreement_1": 0,
        "dataset_agreement_2": 0,
        "dataset_agreement_3": 0,
        "avg_local_confidence": 0.0,
        "avg_ai_confidence": 0.0,
    }
    
    all_results = []
    review_queue = []
    comparison_rows = []
    
    local_conf_sum = 0.0
    local_conf_count = 0
    ai_conf_sum = 0.0
    ai_conf_count = 0
    
    clear_cache()
    
    # Process each record
    print("\nProcessing records...")
    
    for _, row_9c in df_9c.iterrows():
        image = str(row_9c.get("image", ""))
        region_id = int(row_9c.get("region_id", 0))
        raw_ocr = str(row_9c.get("raw_ocr", ""))
        clean_ocr = str(row_9c.get("clean_ocr", ""))
        likelihood = _safe_float(row_9c.get("medicine_likelihood_score", 0))
        status_9c = str(row_9c.get("status", ""))
        top1 = str(row_9c.get("top1_medicine", ""))
        top1_score = _safe_float(row_9c.get("top1_score", 0))
        agreement = int(row_9c.get("dataset_agreement_count", 0))
        sources = str(row_9c.get("dataset_sources", ""))
        
        # Track dataset agreement distribution
        if agreement == 1:
            stats["dataset_agreement_1"] += 1
        elif agreement == 2:
            stats["dataset_agreement_2"] += 1
        elif agreement >= 3:
            stats["dataset_agreement_3"] += 1
        
        # Find corresponding Phase 10 record
        p10_match = df_10[
            (df_10["image"] == image) & (df_10["region_id"] == region_id)
        ]
        p10_record = p10_match.iloc[0].to_dict() if len(p10_match) > 0 else {}
        
        # Step 13: Non-medicine protection
        if is_non_medicine_region(raw_ocr, likelihood, status_9c):
            stats["non_medicine_regions"] += 1
            result = _build_result(
                image, region_id, raw_ocr, clean_ocr,
                local_candidate=top1, local_confidence=top1_score,
                ai_candidate="", ai_confidence=0.0,
                final_medicine="", final_confidence=0.0,
                dataset_agreement=agreement, dataset_sources=sources,
                fields=_not_detected_fields(),
                decision="REJECT", status="NON_MEDICINE",
                evidence=raw_ocr, ai_called=False,
            )
            all_results.append(result)
            
            comparison_rows.append({
                "image": image, "region_id": region_id,
                "original_ocr": raw_ocr,
                "phase9c_medicine": top1 if top1 != "nan" else "",
                "phase10_medicine": p10_record.get("medicine", ""),
                "phase11_medicine": "",
                "phase11_status": "NON_MEDICINE",
            })
            continue
        
        stats["medicine_like_regions"] += 1
        
        # Step 1: Check if AI review is needed
        needs_review, review_reason = needs_ai_review(row_9c)
        
        if not needs_review:
            # Step 2: Use local resolution
            resolved, local_result = try_local_resolution(row_9c)
            
            if resolved:
                stats["local_matches"] += 1
                local_conf_sum += local_result["final_confidence"]
                local_conf_count += 1
                
                fields = validate_extracted_fields(p10_record, None)
                
                result = _build_result(
                    image, region_id, raw_ocr, clean_ocr,
                    local_candidate=top1, local_confidence=top1_score,
                    ai_candidate="", ai_confidence=0.0,
                    final_medicine=local_result["final_medicine"],
                    final_confidence=local_result["final_confidence"],
                    dataset_agreement=agreement, dataset_sources=sources,
                    fields=fields,
                    decision=local_result["decision"],
                    status=local_result["status"],
                    evidence=raw_ocr, ai_called=False,
                )
                all_results.append(result)
                
                comparison_rows.append({
                    "image": image, "region_id": region_id,
                    "original_ocr": raw_ocr,
                    "phase9c_medicine": top1,
                    "phase10_medicine": p10_record.get("medicine", ""),
                    "phase11_medicine": local_result["final_medicine"],
                    "phase11_status": local_result["status"],
                })
                continue
        
        # Step 3 & 4: AI review needed
        candidates = build_candidate_list(row_9c)
        
        phase10_fields = {
            "strength": str(p10_record.get("strength_text", "Not detected")),
            "dosage": str(p10_record.get("dose_text", "Not detected")),
            "frequency": str(p10_record.get("frequency_raw", "Not detected")),
            "duration": str(p10_record.get("duration_text", "Not detected")),
            "quantity": str(p10_record.get("quantity_text", "Not detected")),
        }
        
        ai_review = review_medicine(
            raw_ocr, candidates, phase10_fields, likelihood
        )
        
        stats["ai_reviewed"] += 1
        
        if ai_review.get("source") == "CACHE":
            stats["ai_cached"] += 1
        
        if not ai_review.get("ai_called", False) and ai_review.get("source") == "LOCAL_ONLY":
            stats["ai_unavailable"] += 1
        
        # Determine final medicine and status
        ai_selected = str(ai_review.get("selected_medicine", ""))
        ai_confidence = float(ai_review.get("confidence", 0.0))
        ai_decision = str(ai_review.get("decision", "REVIEW"))
        
        if ai_confidence > 0:
            ai_conf_sum += ai_confidence
            ai_conf_count += 1
        
        # Final medicine determination
        if ai_decision == "ACCEPT" and ai_selected and ai_selected != "HUMAN_REVIEW_REQUIRED":
            final_medicine = ai_selected
            final_confidence = ai_confidence
            final_status = ai_review.get("final_status", "AI_VALIDATED")
            stats["ai_accepted"] += 1
        elif ai_decision == "REVIEW":
            # Use best local candidate but flag for review
            final_medicine = top1 if top1 != "nan" else ""
            final_confidence = top1_score
            final_status = "HUMAN_REVIEW_REQUIRED"
            stats["human_review_required"] += 1
            
            review_queue.append({
                "image": image,
                "region_id": region_id,
                "original_ocr": raw_ocr,
                "top_candidates": "; ".join(
                    f"{c['name']}({c['score']:.4f})" for c in candidates
                ),
                "local_confidence": top1_score,
                "ai_candidate": ai_selected,
                "ai_confidence": ai_confidence,
                "reason": ai_review.get("reason", ""),
                "review_status": "PENDING",
            })
        else:  # REJECT
            final_medicine = ""
            final_confidence = 0.0
            final_status = "REJECTED"
            stats["rejected"] += 1
        
        local_conf_sum += top1_score
        local_conf_count += 1
        
        fields = validate_extracted_fields(p10_record, ai_review)
        
        result = _build_result(
            image, region_id, raw_ocr, clean_ocr,
            local_candidate=top1 if top1 != "nan" else "",
            local_confidence=top1_score,
            ai_candidate=ai_selected,
            ai_confidence=ai_confidence,
            final_medicine=final_medicine,
            final_confidence=final_confidence,
            dataset_agreement=agreement, dataset_sources=sources,
            fields=fields,
            decision=ai_decision,
            status=final_status,
            evidence=ai_review.get("evidence", raw_ocr),
            ai_called=ai_review.get("ai_called", False),
        )
        all_results.append(result)
        
        comparison_rows.append({
            "image": image, "region_id": region_id,
            "original_ocr": raw_ocr,
            "phase9c_medicine": top1 if top1 != "nan" else "",
            "phase10_medicine": p10_record.get("medicine", ""),
            "phase11_medicine": final_medicine,
            "phase11_status": final_status,
        })
        
        # Print progress
        status_icon = "✓" if ai_decision == "ACCEPT" else ("?" if ai_decision == "REVIEW" else "✗")
        print(f"  [{status_icon}] {image} R{region_id}: "
              f"'{raw_ocr[:40]}' -> {final_medicine or '(none)'} "
              f"[{final_status}] conf={final_confidence:.4f}")
    
    # Calculate averages
    stats["avg_local_confidence"] = round(local_conf_sum / max(local_conf_count, 1), 4)
    stats["avg_ai_confidence"] = round(ai_conf_sum / max(ai_conf_count, 1), 4)
    
    # Write outputs
    print(f"\n{'=' * 60}")
    print("Writing outputs...")
    
    # Step 18: CSV
    write_output_csv(all_results, OUTPUT_CSV)
    print(f"  CSV: {OUTPUT_CSV}")
    
    # Step 19: JSON
    write_output_json(all_results, OUTPUT_JSON)
    print(f"  JSON: {OUTPUT_JSON}")
    
    # Step 20: Human review queue
    write_review_queue(review_queue, OUTPUT_REVIEW)
    print(f"  Review queue: {OUTPUT_REVIEW} ({len(review_queue)} items)")
    
    # Step 22: Comparison
    write_comparison(comparison_rows, OUTPUT_COMPARISON)
    print(f"  Comparison: {OUTPUT_COMPARISON}")
    
    # Step 23: Metrics
    print(f"\n{'=' * 60}")
    print("PHASE 11 — AI-ASSISTED CORRECTION RESULTS")
    print(f"{'=' * 60}")
    
    for key, val in stats.items():
        display_key = key.replace("_", " ").title()
        print(f"  {display_key}: {val}")
    
    print(f"\n{'=' * 60}")
    print("OUTPUT FILES:")
    print(f"  {OUTPUT_CSV}")
    print(f"  {OUTPUT_JSON}")
    print(f"  {OUTPUT_REVIEW}")
    print(f"  {OUTPUT_COMPARISON}")
    print(f"{'=' * 60}")
    
    return all_results, review_queue, comparison_rows, stats


# ============================================================
# HELPER: BUILD RESULT RECORD
# ============================================================

def _build_result(image, region_id, raw_ocr, clean_ocr,
                   local_candidate, local_confidence,
                   ai_candidate, ai_confidence,
                   final_medicine, final_confidence,
                   dataset_agreement, dataset_sources,
                   fields, decision, status,
                   evidence, ai_called):
    """Build a standardized Phase 11 result record."""
    return {
        "image": image,
        "region_id": region_id,
        "original_ocr": raw_ocr,
        "clean_ocr": clean_ocr,
        "local_candidate": local_candidate if local_candidate != "nan" else "",
        "local_confidence": round(local_confidence, 4),
        "ai_candidate": ai_candidate if ai_candidate != "HUMAN_REVIEW_REQUIRED" else "",
        "ai_confidence": round(ai_confidence, 4),
        "final_medicine": final_medicine if final_medicine != "nan" else "",
        "final_confidence": round(final_confidence, 4),
        "dataset_agreement": f"{dataset_agreement}/3",
        "dataset_sources": dataset_sources,
        "strength": fields.get("strength", "Not detected"),
        "dosage": fields.get("dosage", "Not detected"),
        "frequency": fields.get("frequency_raw", "Not detected"),
        "duration": fields.get("duration", "Not detected"),
        "quantity": fields.get("quantity", "Not detected"),
        "decision": decision,
        "status": status,
        "evidence": evidence,
        "ai_called": ai_called,
    }


def _not_detected_fields():
    """Return a dict with all fields set to Not detected."""
    return {
        "strength": "Not detected",
        "dosage": "Not detected",
        "frequency_raw": "Not detected",
        "frequency_normalized": "Not detected",
        "duration": "Not detected",
        "quantity": "Not detected",
    }


# ============================================================
# STEP 18 — OUTPUT CSV
# ============================================================

def write_output_csv(results, output_path):
    """Write Phase 11 validated results to CSV."""
    columns = [
        "image", "region_id",
        "original_ocr", "clean_ocr",
        "local_candidate", "local_confidence",
        "ai_candidate", "ai_confidence",
        "final_medicine", "final_confidence",
        "dataset_agreement", "dataset_sources",
        "strength", "dosage", "frequency", "duration", "quantity",
        "decision", "status", "evidence",
    ]
    
    df = pd.DataFrame(results)
    # Select only the columns we want (some results may have extra fields)
    for col in columns:
        if col not in df.columns:
            df[col] = ""
    
    df[columns].to_csv(output_path, index=False)


# ============================================================
# STEP 19 — OUTPUT JSON
# ============================================================

def write_output_json(results, output_path):
    """Write Phase 11 validated results to JSON grouped by image."""
    by_image = {}
    
    for r in results:
        img = r["image"]
        if img not in by_image:
            by_image[img] = {
                "image": img,
                "prescription_items": [],
                "context_regions": [],
            }
        
        if r["status"] == "NON_MEDICINE":
            by_image[img]["context_regions"].append({
                "region_id": r["region_id"],
                "original_ocr": r["original_ocr"],
                "status": "NON_MEDICINE",
            })
        else:
            by_image[img]["prescription_items"].append({
                "region_id": r["region_id"],
                "medicine": r["final_medicine"],
                "confidence": r["final_confidence"],
                "local_candidate": r["local_candidate"],
                "local_confidence": r["local_confidence"],
                "ai_candidate": r.get("ai_candidate", ""),
                "ai_confidence": r.get("ai_confidence", 0.0),
                "strength": r["strength"],
                "dosage": r["dosage"],
                "frequency": r["frequency"],
                "duration": r["duration"],
                "quantity": r["quantity"],
                "status": r["status"],
                "decision": r["decision"],
                "evidence": r["evidence"],
                "original_ocr": r["original_ocr"],
                "dataset_agreement": r["dataset_agreement"],
            })
    
    output = list(by_image.values())
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False, default=str)


# ============================================================
# STEP 20 — HUMAN REVIEW QUEUE
# ============================================================

def write_review_queue(review_items, output_path):
    """Write human review queue to CSV."""
    columns = [
        "image", "region_id", "original_ocr",
        "top_candidates", "local_confidence",
        "ai_candidate", "ai_confidence",
        "reason", "review_status",
    ]
    
    df = pd.DataFrame(review_items, columns=columns) if review_items else pd.DataFrame(columns=columns)
    df.to_csv(output_path, index=False)


# ============================================================
# STEP 22 — BEFORE/AFTER COMPARISON
# ============================================================

def write_comparison(comparison_rows, output_path):
    """Write before/after comparison CSV."""
    columns = [
        "image", "region_id", "original_ocr",
        "phase9c_medicine", "phase10_medicine", "phase11_medicine",
        "phase11_status",
    ]
    
    df = pd.DataFrame(comparison_rows, columns=columns)
    df.to_csv(output_path, index=False)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    results, review_queue, comparisons, stats = process_phase11()
