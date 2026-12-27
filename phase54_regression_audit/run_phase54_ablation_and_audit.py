"""
Phase 54 Regression Audit & Ablation Engine
Reproduces predictions for all 52 ground truth lines across 5 ablation configurations,
calculates micro-averaged CER, WER, Exact-Match accuracy, and medicine identification accuracy,
and outputs per-line forensic evidence.
"""
import os
import sys
import csv
import json
import time
from typing import Dict, Any, List, Tuple

sys.path.insert(0, "e:/Trocr")
from phase53_enhanced_ocr.lexicon.medical_lexicon_postprocessor import MedicalLexiconPostProcessor
from phase45_region_first.phase46f.retrieval.medicine_index import MedicineIndex

def char_levenshtein(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return char_levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def word_levenshtein(ref_words: List[str], hyp_words: List[str]) -> int:
    if len(ref_words) < len(hyp_words):
        return word_levenshtein(hyp_words, ref_words)
    if len(hyp_words) == 0:
        return len(ref_words)
    previous_row = range(len(hyp_words) + 1)
    for i, w1 in enumerate(ref_words):
        current_row = [i + 1]
        for j, w2 in enumerate(hyp_words):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (w1.lower() != w2.lower())
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

def safe_token_lexicon_correct(raw_text: str, lexicon_proc: MedicalLexiconPostProcessor) -> str:
    """
    Safely applies medical lexicon spell correction ONLY to medicine tokens
    while preserving strength, units, route, frequency, and duration text intact.
    """
    tokens = raw_text.split()
    corrected_tokens = []
    for tok in tokens:
        # Don't modify numbers, units (mg, ml, gm), frequencies (OD, BD, TDS), or routes (IV, Oral)
        if (tok.isdigit() or 
            tok.lower() in ("mg", "gm", "g", "ml", "mcg", "iv", "im", "po", "od", "bd", "tds", "qds", "hs", "sos", "1-0-1", "1-0-0", "1-1-1", "0-0-1", "tab", "cap", "inj", "syp", "for", "days", "day", "x")):
            corrected_tokens.append(tok)
        else:
            # Check if token is a corrupted brand name
            res = lexicon_proc.correct_ocr_text(tok)
            corr = res.get("corrected_text", tok)
            # Only accept correction if length and edit distance are reasonable
            if corr and len(corr) > 2 and char_levenshtein(tok.lower(), corr.lower()) <= 3:
                corrected_tokens.append(corr)
            else:
                corrected_tokens.append(tok)
    return " ".join(corrected_tokens)

def run_phase54_audit():
    audit_dir = "e:/Trocr/phase54_regression_audit"
    os.makedirs(os.path.join(audit_dir, "reports"), exist_ok=True)
    os.makedirs(os.path.join(audit_dir, "results"), exist_ok=True)

    gt_path = "e:/Trocr/data/ground_truth/ground_truth.csv"
    with open(gt_path, "r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    print(f"[PHASE54_AUDIT] Loaded {len(records)} reference lines from {gt_path}")

    lexicon_proc = MedicalLexiconPostProcessor()
    med_index = MedicineIndex()

    # Configurations:
    # A: Phase51 Baseline (raw_ocr)
    # B: Phase53 TrOCR / Paddle Fusion without Lexicon (fused_text = paddle if available else trocr)
    # C: Phase53 Complete with Truncating Lexicon (old Phase 53)
    # D: Phase53 Lexicon as Candidate Generator Only (raw_ocr preserved for text, lexicon used for retrieval)
    # E: Phase53 Safe Token-Level Lexicon Pipeline (non-truncating token spell-corrector)

    config_names = ["A_phase51_baseline", "B_ocr_fusion_no_lexicon", "C_phase53_truncating_lexicon", "D_lexicon_candidate_gen_only", "E_phase53_safe_token_pipeline"]
    
    per_line_results = []
    ablation_summary = {}

    for cfg in config_names:
        total_char_dist = 0
        total_ref_chars = 0
        total_word_dist = 0
        total_ref_words = 0
        exact_matches = 0
        med_correct_matches = 0
        total_med_lines = 0

        for rec in records:
            gt_text = rec["ground_truth_text"].strip()
            raw_ocr = rec["raw_ocr"].strip()
            trocr_txt = rec.get("trocr_text", raw_ocr).strip()
            paddle_txt = rec.get("paddle_text", raw_ocr).strip()
            expected_med = rec.get("medicine", "").strip()

            # Determine prediction based on config
            if cfg == "A_phase51_baseline":
                pred_text = raw_ocr
            elif cfg == "B_ocr_fusion_no_lexicon":
                # Ensemble select paddle if paddle is valid else trocr
                pred_text = paddle_txt if paddle_txt and len(paddle_txt) >= len(trocr_txt) else trocr_txt
            elif cfg == "C_phase53_truncating_lexicon":
                pred_text = lexicon_proc.correct_ocr_text(raw_ocr).get("corrected_text", raw_ocr)
            elif cfg == "D_lexicon_candidate_gen_only":
                pred_text = raw_ocr # Text string preserved 100%
            elif cfg == "E_phase53_safe_token_pipeline":
                pred_text = safe_token_lexicon_correct(raw_ocr, lexicon_proc)

            # Character Edit Distance
            cdist = char_levenshtein(gt_text, pred_text)
            total_char_dist += cdist
            total_ref_chars += len(gt_text)

            # Word Edit Distance
            ref_w = gt_text.split()
            pred_w = pred_text.split()
            wdist = word_levenshtein(ref_w, pred_w)
            total_word_dist += wdist
            total_ref_words += len(ref_w)

            # Exact Match
            is_exact = (gt_text.lower() == pred_text.lower())
            if is_exact:
                exact_matches += 1

            # Medicine Identification Accuracy
            if expected_med and expected_med != "Not confidently identified":
                total_med_lines += 1
                cands = med_index.search_medicine(pred_text, top_k=1)
                if cands and (expected_med.lower() in cands[0].get("normalized_brand_name", "").lower() or cands[0].get("normalized_brand_name", "").lower() in expected_med.lower()):
                    med_correct_matches += 1

            if cfg == "E_phase53_safe_token_pipeline":
                per_line_results.append({
                    "image": rec["image"],
                    "line_id": rec["line_id"],
                    "ground_truth": gt_text,
                    "phase51_raw_ocr": raw_ocr,
                    "trocr_text": trocr_txt,
                    "paddle_text": paddle_txt,
                    "phase53_truncating_pred": lexicon_proc.correct_ocr_text(raw_ocr).get("corrected_text", raw_ocr),
                    "safe_token_pred": pred_text,
                    "char_edit_distance": cdist,
                    "word_edit_distance": wdist,
                    "exact_match": is_exact
                })

        cer = (total_char_dist / float(total_ref_chars)) * 100 if total_ref_chars > 0 else 0.0
        wer = (total_word_dist / float(total_ref_words)) * 100 if total_ref_words > 0 else 0.0
        exact_acc = (exact_matches / float(len(records))) * 100
        med_acc = (med_correct_matches / float(total_med_lines)) * 100 if total_med_lines > 0 else 0.0

        ablation_summary[cfg] = {
            "total_samples": len(records),
            "total_ref_chars": total_ref_chars,
            "total_char_edit_dist": total_char_dist,
            "micro_cer_pct": round(cer, 2),
            "total_ref_words": total_ref_words,
            "total_word_edit_dist": total_word_dist,
            "micro_wer_pct": round(wer, 2),
            "exact_matches": exact_matches,
            "exact_match_acc_pct": round(exact_acc, 2),
            "medicine_queries": total_med_lines,
            "medicine_correct_matches": med_correct_matches,
            "medicine_accuracy_pct": round(med_acc, 2)
        }

    # Save per-line audit results CSV
    line_csv_path = os.path.join(audit_dir, "results", "per_line_audit_predictions.csv")
    with open(line_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_line_results[0].keys()))
        writer.writeheader()
        writer.writerows(per_line_results)

    # Save ablation summary JSON
    summary_json_path = os.path.join(audit_dir, "results", "ablation_summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(ablation_summary, f, indent=2)

    print("[PHASE54_AUDIT] Forensic Ablation Summary:")
    for k, v in ablation_summary.items():
        print(f"  {k:30s} -> CER: {v['micro_cer_pct']:6.2f}% | WER: {v['micro_wer_pct']:6.2f}% | Exact Acc: {v['exact_match_acc_pct']:5.2f}% | Med Acc: {v['medicine_accuracy_pct']:5.2f}%")

if __name__ == "__main__":
    run_phase54_audit()
