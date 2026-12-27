import json
import csv
import os
import difflib
import sys
sys.path.append(r"E:\Trocr")

from medicine_normalizer import normalize_text
from medicine_extractor import extract_medicine_candidate

try:
    import config
    ACCEPT_THRESHOLD = getattr(config, 'MEDICINE_MATCH_ACCEPT_THRESHOLD', 0.88)
    REVIEW_THRESHOLD = getattr(config, 'MEDICINE_MATCH_REVIEW_THRESHOLD', 0.70)
except ImportError:
    ACCEPT_THRESHOLD = 0.88
    REVIEW_THRESHOLD = 0.70

RESULTS_DIR = r"E:\Trocr\results"
DATA_DIR = r"E:\Trocr\data"

def load_lexicon():
    lexicon_path = os.path.join(DATA_DIR, "medicine_lexicon.json")
    if not os.path.exists(lexicon_path):
        return []
    with open(lexicon_path, "r", encoding="utf-8") as f:
        return json.load(f)

def fuzzy_match(normalized_candidate, lexicon):
    if not normalized_candidate:
        return None, None, 0.0
        
    best_match = None
    best_generic = None
    best_score = 0.0
    
    for entry in lexicon:
        canonical = entry.get("canonical_name", "")
        generic = entry.get("generic_name", "Not available")
        aliases = entry.get("aliases", [])
        
        # Test against canonical and aliases
        tests = [canonical] + aliases
        for t in tests:
            norm_t = normalize_text(t)
            # using SequenceMatcher for fuzzy matching
            score = difflib.SequenceMatcher(None, normalized_candidate, norm_t).ratio()
            if score > best_score:
                best_score = score
                best_match = canonical
                best_generic = generic
                
    return best_match, best_generic, best_score

def main():
    phase8_json = os.path.join(RESULTS_DIR, "phase8_region_ocr.json")
    if not os.path.exists(phase8_json):
        print(f"File not found: {phase8_json}")
        return
        
    with open(phase8_json, "r", encoding="utf-8") as f:
        phase8_data = json.load(f)
        
    lexicon = load_lexicon()
    
    output_results = []
    output_csv = []
    
    total_images = len(phase8_data.keys())
    total_ocr_regions = 0
    total_candidates = 0
    total_matched = 0
    total_review = 0
    total_no_match = 0
    total_repetitive = 0
    
    print("============================================================")
    print("PHASE 9 — INTELLIGENT MEDICINE CORRECTION")
    print("============================================================")
    
    for img_name, img_data in phase8_data.items():
        regions = img_data.get("regions", [])
        
        img_results = []
        for r in regions:
            total_ocr_regions += 1
            raw_ocr = r.get("raw_ocr", "")
            orig_status = r.get("status", "OK")
            
            # Preserve original error status
            if orig_status in ["EMPTY", "REPETITIVE_OUTPUT", "SUSPICIOUS"]:
                # skip matching but record it
                if orig_status == "REPETITIVE_OUTPUT":
                    total_repetitive += 1
                
                res = {
                    "source_image": img_name,
                    "region_id": r.get("region_id"),
                    "raw_ocr": raw_ocr,
                    "medicine_candidate": None,
                    "normalized_candidate": None,
                    "matched_medicine": None,
                    "generic_name": None,
                    "similarity_score": 0.0,
                    "status": orig_status
                }
                img_results.append(res)
                output_csv.append(res)
                continue
                
            total_candidates += 1
                
            med_candidate = extract_medicine_candidate(raw_ocr)
            norm_candidate = normalize_text(med_candidate)
            
            matched_med, matched_gen, score = fuzzy_match(norm_candidate, lexicon)
            
            status = "NO_MEDICINE_MATCH"
            final_med = None
            final_gen = None
            
            # safe threshold matching
            if score >= ACCEPT_THRESHOLD:
                status = "MATCHED"
                final_med = matched_med
                final_gen = matched_gen
                total_matched += 1
            elif score >= REVIEW_THRESHOLD:
                status = "MATCHED_WITH_REVIEW"
                final_med = matched_med
                final_gen = matched_gen
                total_review += 1
            else:
                total_no_match += 1
                
            res = {
                "source_image": img_name,
                "region_id": r.get("region_id"),
                "raw_ocr": raw_ocr,
                "medicine_candidate": med_candidate,
                "normalized_candidate": norm_candidate,
                "matched_medicine": final_med,
                "generic_name": final_gen if final_gen else "Not available",
                "similarity_score": round(score, 4),
                "status": status
            }
            img_results.append(res)
            output_csv.append(res)
            
        output_results.append({
            "image": img_name,
            "results": img_results
        })
        
        print(f"\n--- IMAGE: {img_name} ---")
        for res in img_results:
            if res["status"] in ["MATCHED", "MATCHED_WITH_REVIEW", "NO_MEDICINE_MATCH"]:
                print(f"\nRAW OCR:\n{res['raw_ocr']}")
                print(f"MEDICINE CANDIDATE:\n{res['medicine_candidate']}")
                print(f"MATCH:\n{res['matched_medicine'] if res['matched_medicine'] else 'None'}")
                print(f"SIMILARITY:\n{res['similarity_score']}")
                print(f"STATUS:\n{res['status']}")

    print("\n------------------------------------------------------------")
    print(f"Images:\n{total_images}")
    print(f"\nOCR regions:\n{total_ocr_regions}")
    print(f"\nMedicine candidates:\n{total_candidates}")
    print(f"\nMatched:\n{total_matched}")
    print(f"\nMatched with review:\n{total_review}")
    print(f"\nNo match:\n{total_no_match}")
    print(f"\nRepetitive:\n{total_repetitive}")
    print("------------------------------------------------------------")
    print("\nOUTPUT:")
    print(r"E:\Trocr\results\phase9_medicine_extraction.json")
    print(r"E:\Trocr\results\phase9_medicine_extraction.csv")
    print("\nLEXICON:")
    print(r"E:\Trocr\data\medicine_lexicon.json")
    print("\n============================================================")

    # Save outputs
    with open(os.path.join(RESULTS_DIR, "phase9_medicine_extraction.json"), "w", encoding="utf-8") as f:
        json.dump(output_results, f, indent=4)
        
    with open(os.path.join(RESULTS_DIR, "phase9_medicine_extraction.csv"), "w", encoding="utf-8", newline="") as f:
        fieldnames = ["source_image", "region_id", "raw_ocr", "medicine_candidate", "normalized_candidate", "matched_medicine", "generic_name", "similarity_score", "status"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_csv)

if __name__ == "__main__":
    main()
