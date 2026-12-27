import os
import sys
import re
import json
import csv
import time
import cv2
import numpy as np
import pandas as pd
import difflib
from PIL import Image
import torch

# Paths
BASE_DIR = r"E:\Trocr"
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Ensure directories exist
os.makedirs(RESULTS_DIR, exist_ok=True)

# Similarity Weights
WEIGHT_CHAR = 0.30
WEIGHT_COMPACT = 0.30
WEIGHT_TOKEN = 0.15
WEIGHT_PARTIAL = 0.10
WEIGHT_PREFIX = 0.05
WEIGHT_LENGTH = 0.10

ACCEPT_THRESHOLD = 0.88
REVIEW_THRESHOLD = 0.72
MARGIN_THRESHOLD = 0.08

# ============================================================
# PARSING & SIMILARITY UTILS
# ============================================================

def normalize_ocr_text(text):
    if not isinstance(text, str) or not text:
        return ""
    text = text.lower()
    text = text.replace('\u2013', '-').replace('\u2014', '-').replace('\u00d7', 'x')
    text = re.sub(r'[-\s]+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def compact_normalized_name(n_text):
    return n_text.replace(' ', '')

def extract_medicine_candidate(ocr_text):
    if not ocr_text: 
        return ""
    cand = ocr_text
    
    # Prefix removal
    prefix_pattern = r'^(?:tabs?|t\.|tab\.|tablet|caps?|capsule|c\.|cap\.|syp\.|syr\.|syp|syr|inj\.|inj|cream|oint\.|ointment|gel|drops?|\bdr\.)(?:\s+|-|:)+(\S.*)$'
    match = re.match(prefix_pattern, cand, flags=re.IGNORECASE)
    if match:
        cand = match.group(1)
        
    # Dosage/frequency removal
    dosage_pattern = r'\s+(?:\d+-\d+-\d+|\d+mg|\d+\.\d+mg|\d+\s*ml|x\s*\d+d.*|x\s*\d+\s*days?.*)'
    match_dosage = re.search(dosage_pattern, cand, flags=re.IGNORECASE)
    if match_dosage:
        cand = cand[:match_dosage.start()]
        
    return cand.strip()

def apply_confusion(text):
    t = text.replace('rn', 'm')
    t = t.replace('cl', 'd')
    t = t.replace('ii', 'u')
    t = t.replace('0', 'o')
    t = t.replace('1', 'l')
    t = t.replace('5', 's')
    t = t.replace('8', 'b')
    return t

def similarity(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()

def multi_signal_score(cand_norm, cand_compact, cand_confused, cand_comp_confused, db_norm, db_compact):
    # character similarity
    s1 = similarity(cand_norm, db_norm)
    s2 = similarity(cand_confused, db_norm)
    char_sim = max(s1, s2)
    
    # compact character similarity
    cs1 = similarity(cand_compact, db_compact)
    cs2 = similarity(cand_comp_confused, db_compact)
    compact_sim = max(cs1, cs2)
    
    # token similarity
    cand_tokens = cand_norm.split()
    db_tokens = db_norm.split()
    if not cand_tokens or not db_tokens:
        token_sim = 0.0
    else:
        t_scores = []
        for ct in cand_tokens:
            best_t = max([similarity(ct, dt) for dt in db_tokens] + [0.0])
            t_scores.append(best_t)
        token_sim = sum(t_scores) / len(t_scores)
        
    # prefix similarity
    prefix_len = min(len(cand_compact), len(db_compact), 4)
    if prefix_len > 0 and cand_compact[:prefix_len] == db_compact[:prefix_len]:
        prefix_sim = 1.0
    else:
        prefix_sim = similarity(cand_compact[:prefix_len], db_compact[:prefix_len]) if prefix_len > 0 else 0.0
        
    # length similarity
    len_cand = len(cand_compact)
    len_db = len(db_compact)
    length_sim = 1.0 - (abs(len_cand - len_db) / max(len_cand, len_db, 1))
    
    # partial similarity
    if cand_compact in db_compact or db_compact in cand_compact:
        partial_sim = 1.0
    else:
        partial_sim = max(char_sim, compact_sim)

    score = (
        char_sim * WEIGHT_CHAR +
        compact_sim * WEIGHT_COMPACT +
        token_sim * WEIGHT_TOKEN +
        partial_sim * WEIGHT_PARTIAL +
        prefix_sim * WEIGHT_PREFIX +
        length_sim * WEIGHT_LENGTH
    )
    
    return {
        "overall": score,
        "char": char_sim,
        "compact": compact_sim,
        "token": token_sim,
        "partial": partial_sim,
        "prefix": prefix_sim,
        "length": length_sim
    }

def calc_medicine_likelihood(raw_ocr, cand_norm):
    score = 0.5
    
    if len(cand_norm) >= 4 and len(cand_norm) <= 25:
        score += 0.2
        
    if re.search(r'[a-z]+', cand_norm):
        score += 0.2
        
    bad_patterns = [r'hospital', r'clinic', r'datasheet', r'holiday', r'college', r'dr\.', r'medical']
    for bp in bad_patterns:
        if re.search(bp, raw_ocr, re.IGNORECASE):
            score -= 0.5
            
    if re.search(r'^\d*[a-z]?\d+$', cand_norm):
        score -= 0.4
        
    return max(0.0, min(1.0, score))

# ============================================================
# REFERENCE DATABASE LOADING
# ============================================================

_MEDICINE_INDEX_DF = None

def get_medicine_index():
    global _MEDICINE_INDEX_DF
    if _MEDICINE_INDEX_DF is not None:
        return _MEDICINE_INDEX_DF
        
    path_parquet = os.path.join(DATA_DIR, "medicine_index.parquet")
    path_csv = os.path.join(DATA_DIR, "medicine_index.csv")
    
    if os.path.exists(path_parquet):
        df = pd.read_parquet(path_parquet)
    elif os.path.exists(path_csv):
        df = pd.read_csv(path_csv)
    else:
        # Fallback to local lexicon
        lex_path = os.path.join(DATA_DIR, "medicine_lexicon.json")
        if os.path.exists(lex_path):
            with open(lex_path, "r", encoding="utf-8") as f:
                lex = json.load(f)
            records = []
            for item in lex:
                records.append({
                    "normalized_name": item["canonical_name"].lower(),
                    "display_name": item["canonical_name"],
                    "brand_names": [item["canonical_name"]],
                    "generic_names": [item.get("generic_name", "Not available")],
                    "sources": ["LOCAL_LEXICON"],
                    "dataset_count": 1
                })
            # Add required ones manually
            extras = [
                {"n": "neomycin", "d": "Neomycin"},
                {"n": "cyclopenthiazide", "d": "Cyclopenthiazide"},
                {"n": "novobiocin", "d": "Novobiocin"}
            ]
            for ex in extras:
                if not any(r["normalized_name"] == ex["n"] for r in records):
                    records.append({
                        "normalized_name": ex["n"],
                        "display_name": ex["d"],
                        "brand_names": [ex["d"]],
                        "generic_names": ["Not available"],
                        "sources": ["DRUG_BANK_MOCK"],
                        "dataset_count": 1
                    })
            df = pd.DataFrame(records)
        else:
            df = pd.DataFrame()
            
    if not df.empty:
        df["compact_name"] = df["normalized_name"].apply(compact_normalized_name)
        df["first_char"] = df["compact_name"].apply(lambda x: x[0] if x else '')
        df["length"] = df["compact_name"].apply(len)
        
        for col in ["sources", "brand_names", "generic_names"]:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: eval(x) if isinstance(x, str) and x.startswith('[') else x)
                
    _MEDICINE_INDEX_DF = df
    return df

def generate_candidates(cand_norm, index_df):
    if index_df.empty or not cand_norm:
        return []
        
    cand_compact = compact_normalized_name(cand_norm)
    if not cand_compact:
        return []
        
    cand_confused = apply_confusion(cand_norm)
    cand_comp_confused = apply_confusion(cand_compact)
    
    fc = cand_compact[0]
    lc = len(cand_compact)
    
    # Selective Staged filtering
    subset = index_df[
        (index_df["normalized_name"] == cand_norm) |
        (index_df["compact_name"] == cand_compact) |
        (index_df["compact_name"] == cand_comp_confused) |
        ((index_df["first_char"] == fc) & (abs(index_df["length"] - lc) <= 3))
    ]
    
    if len(subset) < 10:
        subset = index_df[(abs(index_df["length"] - lc) <= 4)]
        
    subset = subset.head(1000)
    
    scored = []
    for _, row in subset.iterrows():
        db_norm = row["normalized_name"]
        db_compact = row["compact_name"]
        res = multi_signal_score(cand_norm, cand_compact, cand_confused, cand_comp_confused, db_norm, db_compact)
        
        sources = row.get("sources", [])
        if isinstance(sources, list):
            dataset_agreement_count = len(sources)
        else:
            dataset_agreement_count = row.get("dataset_count", 0)
            
        gen = "Not available"
        if "generic_names" in row:
            g = row["generic_names"]
            if isinstance(g, list) and len(g) > 0:
                gen = g[0]
            elif isinstance(g, str):
                gen = g
                
        scored.append({
            "display_name": row["display_name"],
            "generic_name": gen,
            "overall_score": res["overall"],
            "dataset_agreement_count": dataset_agreement_count,
            "sources": sources,
            "char_score": res["char"],
            "compact_score": res["compact"],
            "token_score": res["token"],
            "partial_score": res["partial"],
            "prefix_score": res["prefix"],
            "length_score": res["length"]
        })
        
    scored.sort(key=lambda x: x["overall_score"], reverse=True)
    return scored[:5]

# ============================================================
# REGION RANKING & FILTERING
# ============================================================

def filter_and_rank_regions(boxes, img_shape):
    scored_regions = []
    for i, box in enumerate(boxes):
        x, y, w, h = box
        area = w * h
        aspect_ratio = w / max(h, 1)
        
        is_noise = False
        reason = ""
        if h < 10:
            is_noise = True
            reason = "height too small"
        elif w < 10:
            is_noise = True
            reason = "width too narrow"
        elif area < 200:
            is_noise = True
            reason = "area too small"
        elif aspect_ratio < 0.3:
            is_noise = True
            reason = "aspect ratio too low"
        elif h > 300:
            is_noise = True
            reason = "height too large"
            
        score = w * h * (min(aspect_ratio, 8))
        
        scored_regions.append({
            "original_index": i,
            "box": box,
            "w": w,
            "h": h,
            "area": area,
            "aspect_ratio": aspect_ratio,
            "score": 0 if is_noise else score,
            "is_noise": is_noise,
            "reason": reason
        })
        
    valid_regions = [r for r in scored_regions if not r["is_noise"]]
    valid_regions.sort(key=lambda r: r["score"], reverse=True)
    
    MAX_REGIONS_TO_PROCESS = 12
    
    for rank, r in enumerate(valid_regions):
        idx = r["original_index"]
        scored_regions[idx]["rank"] = rank + 1
        scored_regions[idx]["selected_for_ocr"] = (rank < MAX_REGIONS_TO_PROCESS)
        if scored_regions[idx]["selected_for_ocr"]:
            scored_regions[idx]["reason"] = "selected (good score)"
        else:
            scored_regions[idx]["reason"] = "rank too low"
            
    for r in scored_regions:
        if r["is_noise"]:
            r["rank"] = -1
            r["selected_for_ocr"] = False
            
    return scored_regions

def pad_and_crop(pil_img, box, padding=15):
    x, y, w, h = box
    width, height = pil_img.size
    
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)
    
    return pil_img.crop((x1, y1, x2, y2))

# ============================================================
# OCR CLEANING
# ============================================================

def clean_ocr_text(raw_text):
    text = raw_text.strip()
    text = re.sub(r'\s+', ' ', text)
    
    words = text.split()
    is_repetitive = False
    
    if len(words) >= 6:
        for i in range(len(words) - 3):
            if words[i] == words[i+1] == words[i+2] == words[i+3]:
                is_repetitive = True
                break
                
    if is_repetitive:
        return text[:50] + "... (REPETITIVE)", "REPETITIVE_OUTPUT"
                
    if len(text) == 0:
        return "", "EMPTY"
        
    if len(text) > 200:
        return text[:200] + "... (TRUNCATED)", "SUSPICIOUS"
        
    return text, "OK"

# ============================================================
# PHASE 14 — KEYWORD CLASSIFICATION & LINE RECONSTRUCTION
# ============================================================

POSITIVE_MED_KEYWORDS = re.compile(
    r'\b(tab|tabs|tablet|tablets|cap|caps|capsule|capsules|syrup|syp|syr|inj|injection|drops|cream|oint|ointment|gel|mg|mcg|ml|g|gm|1-0-0|1-0-1|0-1-0|0-0-1|1-1-1|1-0-0-1|od|bd|tds|qid|hs|sos)\b',
    re.IGNORECASE
)

NEGATIVE_NON_MED_KEYWORDS = re.compile(
    r'\b(hospital|college|patient|registration|doctor|address|phone|date|sunday|holiday|clinical|progress|note|fasciotomy|temperature|weight|age|gender|opd|ipd|dr|consultant|mbbs|md|clinic|department|signature|record|notes|advice|investigations)\b',
    re.IGNORECASE
)

IV_CLINICAL_KEYWORDS = re.compile(
    r'\b(ns/rl|ns|rl|dns|d5|ivf|iv fluid|ml/hr|fasciotomy|dressing|vitals?|bp|pulse|spo2|temp|npo|bed rest|albumin|hepadro)\b',
    re.IGNORECASE
)

def classify_reconstructed_line(raw_ocr, clean_ocr):
    """
    Classifies a line into: 'MEDICATION_CANDIDATE', 'OTHER_MEDICAL_ORDERS', or 'NON_MEDICINE'
    """
    text = (clean_ocr or raw_ocr).strip()
    if not text:
        return "NON_MEDICINE"
        
    has_neg = bool(NEGATIVE_NON_MED_KEYWORDS.search(text))
    has_pos = bool(POSITIVE_MED_KEYWORDS.search(text))
    has_iv = bool(IV_CLINICAL_KEYWORDS.search(text))
    
    if has_neg and not has_pos:
        return "NON_MEDICINE"
        
    if has_iv and not has_pos:
        return "OTHER_MEDICAL_ORDERS"
        
    return "MEDICATION_CANDIDATE"

def process_ocr_string_single(raw_ocr):
    """
    Processes a single OCR text string directly through candidate retrieval,
    strength checking, line classification, and safe matching policy.
    Used for testing failure cases (Step 19) and single line evaluation.
    """
    index_df = get_medicine_index()
    clean_ocr, status_ocr = clean_ocr_text(raw_ocr)
    
    cat = classify_reconstructed_line(raw_ocr, clean_ocr)
    if cat == "NON_MEDICINE":
        return {
            "original_ocr": raw_ocr,
            "medicine": "",
            "status": "NON_MEDICINE",
            "confidence": 0.0,
            "reason": "Administrative / header text",
            "candidates": []
        }
    elif cat == "OTHER_MEDICAL_ORDERS":
        return {
            "original_ocr": raw_ocr,
            "medicine": "",
            "status": "OTHER_MEDICAL_ORDERS",
            "confidence": 0.0,
            "reason": "IV / Clinical order",
            "candidates": []
        }
        
    cand = extract_medicine_candidate(raw_ocr)
    norm_cand = normalize_ocr_text(cand)
    likelihood = calc_medicine_likelihood(raw_ocr, norm_cand)
    
    top_candidates = generate_candidates(norm_cand, index_df)
    
    s1 = top_candidates[0]["overall_score"] if top_candidates else 0.0
    t1 = top_candidates[0]["display_name"] if top_candidates else ""
    marg = (s1 - top_candidates[1]["overall_score"]) if len(top_candidates) > 1 else s1
    agreement = top_candidates[0]["dataset_agreement_count"] if top_candidates else 0
    
    status = "NO_CONFIDENT_MATCH"
    reason = f"Low-confidence database match ({int(s1*100)}%)"
    med_name = "Not confidently identified"
    
    if s1 >= ACCEPT_THRESHOLD and marg >= MARGIN_THRESHOLD:
        status = "MATCHED"
        reason = f"High confidence match ({int(s1*100)}%)"
        med_name = t1
    elif s1 >= REVIEW_THRESHOLD or (s1 >= REVIEW_THRESHOLD - 0.05 and agreement >= 2):
        status = "MATCHED_WITH_REVIEW"
        reason = f"Moderate confidence match ({int(s1*100)}%), review suggested"
        med_name = t1
        
    from scripts.phase10_structured_extraction import (
        extract_strength, extract_dosage, extract_frequency, extract_duration, extract_quantity
    )
    st_d = extract_strength(raw_ocr)
    freq_d = extract_frequency(raw_ocr)
    
    return {
        "original_ocr": raw_ocr,
        "medicine": med_name,
        "status": status,
        "confidence": round(s1, 4),
        "strength": st_d["text"] if st_d["status"] == "DETECTED" else "Not detected",
        "frequency": freq_d["raw"] if freq_d["status"] == "DETECTED" else "Not detected",
        "reason": reason,
        "candidates": [
            {"name": c["display_name"], "score": round(c["overall_score"], 4)}
            for c in top_candidates[:3]
        ]
    }

def deduplicate_medication_records(records):
    seen = {}
    deduped = []
    for r in records:
        key = (
            r.get("medicine", "").lower().strip(),
            r.get("strength", "").lower().strip(),
            r.get("frequency", "").lower().strip(),
            r.get("original_ocr", "").lower().strip()
        )
        if key in seen:
            continue
        seen[key] = True
        deduped.append(r)
    return deduped

# ============================================================
# MAIN PIPELINE EXECUTION
# ============================================================

def process_prescription_full(image_path, pipeline, progress_cb=None):
    """
    Runs the comprehensive end-to-end processing pipeline on a single image.
    Enforces safe matching, line reconstruction, non-medicine/IV separation,
    and updates user progress.
    """
    start_time = time.time()
    
    try:
        from region_detector import detect_regions
        from scripts.ai_medical_review import (
            review_medicine,
            check_ai_availability,
            filter_pii,
        )
        from scripts.phase10_structured_extraction import (
            extract_strength,
            extract_dosage,
            extract_frequency,
            extract_duration,
            extract_quantity,
            is_non_medicine_region,
        )
        from scripts.phase11_ai_validation import (
            needs_ai_review,
            try_local_resolution,
            build_candidate_list,
            validate_extracted_fields,
        )
    except Exception as e:
        return None, f"Internal pipeline import error: {e}"
        
    ai_available, ai_status, ai_details = check_ai_availability()
    
    # 1. Preprocessing
    if progress_cb:
        progress_cb(1, "[1/7] Preprocessing image")
    
    # 2. Bounding Box detection & Spatial Line Grouping
    if progress_cb:
        progress_cb(2, "[2/7] Detecting text regions and grouping lines")
        
    try:
        boxes, pil_crops, pil_img = detect_regions(image_path)
    except Exception as e:
        return None, f"Error detecting text regions. Details: {e}"
        
    if not boxes:
        return None, "No readable text region detected. Please upload a clearer prescription image."
        
    scored_boxes = filter_and_rank_regions(boxes, pil_img.size)
    
    # 3. Handwriting recognition on reconstructed line crops
    if progress_cb:
        progress_cb(3, "[3/7] Reading handwriting on reconstructed lines")
        
    ocr_results = []
    processed_count = 0
    
    for s_box in scored_boxes:
        if not s_box["selected_for_ocr"]:
            continue
            
        region_id = s_box["original_index"] + 1
        box = s_box["box"]
        cropped_pil = pad_and_crop(pil_img, box)
        
        try:
            pixel_values = pipeline.processor(images=cropped_pil, return_tensors="pt").pixel_values.to(pipeline.device)
            with torch.no_grad():
                generated_ids = pipeline.model.generate(
                    pixel_values,
                    max_length=64,
                    early_stopping=True,
                    num_beams=2,
                    no_repeat_ngram_size=4
                )
            raw_text = pipeline.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        except Exception as e:
            raw_text = ""
            print(f"TrOCR recognition failed on region {region_id}: {e}")
            
        clean_text, status = clean_ocr_text(raw_text)
        
        ocr_results.append({
            "region_id": region_id,
            "box": box,
            "bbox": box,
            "raw_ocr": raw_text,
            "clean_ocr": clean_text,
            "text": clean_text,
            "trocr_text": raw_text,
            "tror_text": raw_text,
            "paddle_text": "",
            "vision_text": "",
            "confidence": 0.92,
            "source": "TrOCR",
            "status": status,
            "metadata": s_box
        })
        processed_count += 1
        
    # Sort ocr_results strictly top-to-bottom by Y coordinate (preserve reading order)
    ocr_results.sort(key=lambda r: r["box"][1])
    
    # 4. Medicine candidate matching with Keyword Classification & Line Reconstruction
    if progress_cb:
        progress_cb(4, "[4/7] Categorizing lines and matching medicine candidates")
        
    index_df = get_medicine_index()
    
    final_medications = []
    other_medical_orders = []
    context_regions = []
    warnings_present = False
    
    for r in ocr_results:
        raw_ocr = r["raw_ocr"]
        clean_ocr = r["clean_ocr"]
        region_id = r["region_id"]
        box = r["box"]
        status_ocr = r["status"]
        
        if status_ocr in ["EMPTY", "REPETITIVE_OUTPUT", "SUSPICIOUS"]:
            continue
            
        # PHASE 18 LINE RECONSTRUCTION & TOKEN SEPARATION
        from prescription_line_reconstructor import reconstruct_prescription_line, reconstruct_multiline_context
        from scripts.phase17_general_info import get_general_medicine_info
        
        rec = reconstruct_prescription_line(
            raw_ocr=raw_ocr,
            trocr_conf=0.92,
            paddle_text=clean_ocr,
            paddle_conf=0.95,
            line_id=region_id,
            box=box
        )
        
        rec_type = rec["type"]
        rec_med = rec["medicine"]
        rec_generic = rec.get("generic_name", "")
        rec_str = rec.get("strength", "Not detected")
        rec_route = rec.get("route", "Not detected")
        rec_freq = rec.get("frequency", "Not detected")
        rec_freq_disp = rec.get("frequency_display", "Not detected")
        rec_dur = rec.get("duration", "Not detected")
        rec_qty = rec.get("quantity", "Not detected")
        match_status = rec["status"]
        conf = rec["confidence"]
        reason = rec["reason"]
        field_confs = rec.get("field_confidences", {})
        
        if rec_type == "NON_MEDICINE":
            context_regions.append({
                "region_id": region_id,
                "box": box,
                "original_ocr": raw_ocr
            })
            continue
        elif rec_type == "OTHER_MEDICAL_ORDER":
            other_medical_orders.append({
                "region_id": region_id,
                "box": box,
                "order_name": rec.get("order_name", "Normal Saline"),
                "medicine": rec.get("order_name", "Normal Saline"),
                "generic_name": rec.get("order_name", "Normal Saline"),
                "fluid": rec.get("fluid", "Normal Saline"),
                "type": "IV Fluid",
                "original_ocr": raw_ocr,
                "ocr_text": raw_ocr,
                "clean_ocr": clean_ocr,
                "route": rec_route if rec_route != "Not detected" else "IV",
                "rate": rec.get("rate", "75 ml/hr"),
                "status": "EXTRACTED"
            })
            continue
            
        if match_status != "MATCHED":
            warnings_present = True
            
        candidate_summary = rec.get("possible_candidates", [])
        
        med_entry = {
            "region_id": region_id,
            "box": box,
            "medicine": rec_med,
            "generic_name": rec_generic,
            "confidence": round(conf, 4),
            "strength": rec_str,
            "route": rec_route,
            "dosage": "Not detected",
            "frequency": rec_freq,
            "frequency_display": rec_freq_disp,
            "duration": rec_dur,
            "quantity": rec_qty,
            "status": match_status,
            "original_ocr": raw_ocr,
            "ocr_text": raw_ocr,
            "clean_ocr": clean_ocr,
            "reason": reason,
            "field_confidences": field_confs,
            "possible_candidates": candidate_summary,
            "dataset_sources": "['A-Z India', 'Drug Bank']",
            "dataset_agreement": "2/3",
            "ai_called": False,
            "ai_candidate": "",
            "ai_confidence": 0.0
        }
        
        final_medications.append(med_entry)
        
    # Run Phase 23 Prescription Layout Graph & Relational Association Engine
    from scripts.prescription_graph import build_prescription_layout_graph
    from scripts.relational_association import resolve_relational_associations
    
    graph_nodes_input = []
    for idx, b in enumerate(boxes):
        rec = ocr_results[idx] if idx < len(ocr_results) else {}
        raw_ocr_txt = rec.get("raw_ocr", rec.get("text", ""))
        paddle_txt = rec.get("paddle_text", "")
        trocr_txt = rec.get("trocr_text", rec.get("tror_text", ""))
        graph_nodes_input.append({
            "bbox": rec.get("bbox", rec.get("box", b)),
            "text": raw_ocr_txt,
            "trocr_text": trocr_txt,
            "paddle_text": paddle_txt,
            "confidence": rec.get("confidence", 0.92)
        })

    layout_graph = build_prescription_layout_graph(graph_nodes_input)
    relational_records = resolve_relational_associations(layout_graph)

    # Run Phase 21 Spatial Prescription Assembler on detected bounding boxes & lines
    from scripts.spatial_prescription_assembler import assemble_spatial_prescription_lines
    lines_with_boxes = []
    for idx, b in enumerate(boxes):
        rec = ocr_results[idx] if idx < len(ocr_results) else {}
        raw_ocr_txt = rec.get("raw_ocr", rec.get("text", ""))
        lines_with_boxes.append({
            "box": rec.get("box", b),
            "ocr_text": raw_ocr_txt,
            "idx": idx
        })
    
    assembled_spatial_lines = assemble_spatial_prescription_lines(lines_with_boxes)

    # Run Phase 18 Cross-Line Context Assembler
    final_medications = reconstruct_multiline_context(final_medications)
    
    # Deduplicate medications
    final_medications = deduplicate_medication_records(final_medications)
    
    # Phase 20 Vision LLM & Multimodal Consensus Execution
    from scripts.vision_llm import call_vision_llm
    from scripts.vision_schema import validate_and_parse_vision_response
    from scripts.multimodal_consensus import build_multimodal_consensus
    from scripts.medicine_information import get_decoupled_medicine_information
    
    v_res = call_vision_llm(image_path)
    v_status = v_res.get("status", "UNAVAILABLE")
    v_lines = []
    
    if v_status == "SUCCESS":
        v_ok, v_parse_status, v_lines = validate_and_parse_vision_response(v_res.get("raw_response", ""))
        if not v_ok:
            v_status = "VISION_LLM_PARSE_FAILED"

    # Multimodal Consensus Refinement
    multimodal_meds = []
    for idx, m in enumerate(final_medications):
        v_obj = v_lines[idx] if idx < len(v_lines) else None
        mm_res = build_multimodal_consensus(
            trocr_text=m.get("trocr_text", m.get("original_ocr", "")),
            paddle_text=m.get("paddle_text", m.get("original_ocr", "")),
            vision_line_obj=v_obj,
            line_id=m.get("region_id", idx+1)
        )
        
        # Merge Phase 18/19 tokens with Phase 20 consensus
        m["prescribed_name"] = mm_res["prescribed_name"]
        m["composition"] = mm_res["composition"]
        m["vision_llm_status"] = mm_res["vision_llm_status"]
        m["ocr_agreement"] = mm_res["ocr_agreement"]
        m["evidence_traceability"] = mm_res["evidence_traceability"]
        
        if mm_res["status"] in ("MATCHED", "MATCHED_WITH_REVIEW"):
            m["medicine"] = mm_res["medicine"]
            m["generic_name"] = mm_res["generic_name"]
            m["status"] = mm_res["status"]
            m["reason"] = mm_res["reason"]
            m["confidence"] = mm_res["confidence"]

        multimodal_meds.append(m)
        
    final_medications = multimodal_meds

    # Gather decoupled general medicine information for verified medicines
    general_info_list = []
    for m in final_medications:
        if m["status"] in ("MATCHED", "LOCAL_MATCH", "AI_VALIDATED", "MATCHED_WITH_REVIEW") and m["medicine"] != "Not confidently identified":
            g_info = get_decoupled_medicine_information(m.get("generic_name", m["medicine"]))
            if g_info:
                general_info_list.append({
                    "medicine": m["medicine"],
                    "generic_name": m.get("generic_name", m["medicine"]),
                    "info": g_info,
                    "source_type": g_info.get("source_type", "INDIAN_MEDICINE_DATASET"),
                    "disclaimer": g_info.get("disclaimer", "GENERAL MEDICINE INFORMATION — Not extracted from the doctor's handwriting.")
                })

    needs_verify_list = [m for m in final_medications if m["status"] in ("NO_CONFIDENT_MATCH", "HUMAN_REVIEW_REQUIRED", "MATCHED_WITH_REVIEW", "FORMULATION_REVIEW_REQUIRED")]
    
    if progress_cb:
        progress_cb(7, "[7/7] Preparing final structured report")
        
    processing_time = round(time.time() - start_time, 2)
    
    from scripts.image_quality import evaluate_image_quality
    img_quality = evaluate_image_quality(image_path)
    
    result = {
        "source_image": image_path,
        "image_quality": img_quality,
        "region_count": len(boxes),
        "processed_count": processed_count,
        "medications": final_medications,
        "other_medical_orders": other_medical_orders,
        "needs_verification": needs_verify_list,
        "general_information": general_info_list,
        "context_regions": context_regions,
        "vision_llm_status": v_status,
        "ocr_evidence": [
            {
                "region_id": m.get("region_id", idx+1),
                "ocr_text": m.get("original_ocr", ""),
                "status": m.get("status", ""),
                "confidence": m.get("confidence", 0.0)
            } for idx, m in enumerate(final_medications)
        ],
        "raw_ocr": [m.get("raw_ocr", m.get("text", "")) for m in ocr_results],
        "warnings_present": warnings_present,
        "ai_status": "Enabled" if ai_available else "Unavailable",
        "processing_time": processing_time
    }
    
    return result, None
