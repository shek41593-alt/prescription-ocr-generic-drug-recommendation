import os
import json
import csv
import sys
import pandas as pd
import difflib
import re

import kaggle_medicine_loader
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

def normalize_medicine_text(text):
    if not isinstance(text, str) or not text:
        return ""
    text = text.lower()
    text = text.strip()
    text = re.sub(r'[-\s]+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def create_master_df(az_df, info_df, bank_df):
    records = []
    
    if az_df is not None:
        # Check AZ Schema
        cols = az_df.columns.str.lower()
        med_col = 'name' if 'name' in cols else ('medicine_name' if 'medicine_name' in cols else None)
        if med_col:
            for idx, row in az_df.iterrows():
                if pd.isna(row[med_col]): continue
                records.append({
                    "source_dataset": "AZ_INDIA",
                    "source_row_id": idx,
                    "medicine_name": row[med_col],
                    "brand_name": row["brand"] if "brand" in cols else None,
                    "generic_name": row["generic"] if "generic" in cols else None,
                    "composition": row["composition"] if "composition" in cols else None,
                    "strength": None,
                    "dosage_form": row["form"] if "form" in cols else None
                })
                
    if info_df is not None:
        cols = info_df.columns.str.lower()
        med_col = 'drugname' if 'drugname' in cols else ('name' if 'name' in cols else None)
        if med_col:
            for idx, row in info_df.iterrows():
                if pd.isna(row[med_col]): continue
                records.append({
                    "source_dataset": "INDIA_MEDICINES",
                    "source_row_id": idx,
                    "medicine_name": row[med_col],
                    "brand_name": row["brand"] if "brand" in cols else None,
                    "generic_name": row["generic_name"] if "generic_name" in cols else None,
                    "composition": row["composition"] if "composition" in cols else None,
                    "strength": None,
                    "dosage_form": None
                })
                
    if bank_df is not None:
        cols = bank_df.columns.str.lower()
        med_col = 'brand_name' if 'brand_name' in cols else ('brand' if 'brand' in cols else None)
        if med_col:
            for idx, row in bank_df.iterrows():
                if pd.isna(row[med_col]): continue
                records.append({
                    "source_dataset": "INDIA_DRUG_BANK",
                    "source_row_id": idx,
                    "medicine_name": row[med_col],
                    "brand_name": row[med_col],
                    "generic_name": row["generic_name"] if "generic_name" in cols else None,
                    "composition": row["composition"] if "composition" in cols else None,
                    "strength": row["strength"] if "strength" in cols else None,
                    "dosage_form": None
                })
                
    return pd.DataFrame(records)

def build_medicine_index(master_df):
    if master_df.empty:
        return pd.DataFrame()
        
    master_df["normalized_name"] = master_df["medicine_name"].apply(normalize_medicine_text)
    
    grouped = master_df.groupby("normalized_name")
    
    index_records = []
    for norm_name, group in grouped:
        if not norm_name:
            continue
            
        sources = group["source_dataset"].unique().tolist()
        generic_names = group["generic_name"].dropna().unique().tolist()
        brand_names = group["brand_name"].dropna().unique().tolist()
        
        index_records.append({
            "normalized_name": norm_name,
            "display_name": group["medicine_name"].iloc[0],
            "brand_names": brand_names,
            "generic_names": generic_names,
            "sources": sources,
            "dataset_count": len(sources)
        })
        
    index_df = pd.DataFrame(index_records)
    return index_df

def match_candidate(candidate, index_df):
    if not candidate or index_df.empty:
        return None, 0.0, 0, []
        
    norm_cand = normalize_medicine_text(candidate)
    
    # 1st pass: Fast filter (e.g. initial char or subset length)
    # Since we must handle it efficiently, we filter by first letter and length range
    if len(norm_cand) < 2:
        return None, 0.0, 0, []
        
    start_char = norm_cand[0]
    filtered_df = index_df[index_df['normalized_name'].str.startswith(start_char, na=False)]
    
    if filtered_df.empty:
        filtered_df = index_df # fallback
        
    best_score = 0.0
    best_match = None
    best_count = 0
    best_sources = []
    best_generic = None
    
    for idx, row in filtered_df.iterrows():
        score = difflib.SequenceMatcher(None, norm_cand, row["normalized_name"]).ratio()
        if score > best_score:
            best_score = score
            best_match = row["display_name"]
            best_count = row["dataset_count"]
            best_sources = row["sources"]
            best_generic = row["generic_names"][0] if row["generic_names"] else "Not available"
            
    return best_match, best_score, best_count, best_sources, best_generic

def main():
    print("============================================================")
    print("PHASE 9B — INDIAN MEDICINE KNOWLEDGE")
    print("============================================================")
    
    # Authenticate via helper
    auth_success, _ = kaggle_medicine_loader.authenticate_kaggle()
    if not auth_success:
        print("Kaggle authentication is required for Phase 9B.")
        return
        
    # Attempt to load datasets
    res1 = kaggle_medicine_loader.load_az_india()
    res2 = kaggle_medicine_loader.load_india_medicines()
    res3 = kaggle_medicine_loader.load_india_drug_bank()
    
    if res1 is None or res2 is None or res3 is None:
        print("Kaggle authentication is required for Phase 9B.")
        return
        
    az_df, az_file = res1
    im_df, im_file = res2
    db_df, db_file = res3
    
    print("\nDATASETS")
    
    print("\nA-Z India:")
    print(f"File: {az_file}")
    print(f"Rows: {len(az_df)}")
    print(f"Columns: {list(az_df.columns)}")
    
    print("\nIndia Medicines:")
    print(f"File: {im_file}")
    print(f"Rows: {len(im_df)}")
    print(f"Columns: {list(im_df.columns)}")
    
    print("\nALL India Drug Bank:")
    print(f"File: {db_file}")
    print(f"Rows: {len(db_df)}")
    print(f"Columns: {list(db_df.columns)}")
    
    master_df = create_master_df(az_df, im_df, db_df)
    index_df = build_medicine_index(master_df)
    
    print(f"\nMASTER INDEX:")
    print(f"Unique medicines: {len(index_df)}")
    print("------------------------------------------------------------")
    
    # Save index
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        index_df.to_parquet(os.path.join(DATA_DIR, "medicine_index.parquet"))
    except:
        index_df.to_csv(os.path.join(DATA_DIR, "medicine_index.csv"), index=False)
        
    # Process Phase 8 output
    phase8_csv = os.path.join(RESULTS_DIR, "phase8_region_ocr.csv")
    if not os.path.exists(phase8_csv):
        print("Phase 8 output not found.")
        return
        
    df_ocr = pd.read_csv(phase8_csv)
    
    results = []
    
    stat_matched = 0
    stat_review = 0
    stat_no_match = 0
    stat_agree_3 = 0
    stat_agree_2 = 0
    stat_agree_1 = 0
    stat_agree_0 = 0
    
    for idx, row in df_ocr.iterrows():
        raw_ocr = row.get("raw_ocr", "")
        clean_ocr = row.get("clean_ocr", "")
        orig_status = row.get("status", "OK")
        
        if orig_status in ["EMPTY", "REPETITIVE_OUTPUT", "SUSPICIOUS"]:
            results.append({
                "source_image": row.get("image", ""),
                "region_id": row.get("region_id", ""),
                "raw_ocr": raw_ocr,
                "clean_ocr": clean_ocr,
                "medicine_candidate": None,
                "matched_medicine": None,
                "generic_name": None,
                "similarity_score": 0.0,
                "dataset_agreement_count": 0,
                "dataset_sources": [],
                "status": orig_status
            })
            continue
            
        candidate = extract_medicine_candidate(raw_ocr)
        matched_med, score, count, sources, generic = match_candidate(candidate, index_df)
        
        status = "NO_CONFIDENT_MATCH"
        
        if score >= ACCEPT_THRESHOLD:
            status = "MATCHED"
            stat_matched += 1
        elif score >= REVIEW_THRESHOLD:
            status = "MATCHED_WITH_REVIEW"
            stat_review += 1
        else:
            stat_no_match += 1
            matched_med = None
            generic = None
            sources = []
            count = 0
            
        if count == 3: stat_agree_3 += 1
        elif count == 2: stat_agree_2 += 1
        elif count == 1: stat_agree_1 += 1
        else: stat_agree_0 += 1
            
        results.append({
            "source_image": row.get("image", ""),
            "region_id": row.get("region_id", ""),
            "raw_ocr": raw_ocr,
            "clean_ocr": clean_ocr,
            "medicine_candidate": candidate,
            "matched_medicine": matched_med,
            "generic_name": generic if generic else "Not available",
            "similarity_score": round(score, 4),
            "dataset_agreement_count": count,
            "dataset_sources": sources,
            "status": status
        })
        
    df_results = pd.DataFrame(results)
    df_results.to_csv(os.path.join(RESULTS_DIR, "phase9b_medicine_results.csv"), index=False)
    df_results.to_json(os.path.join(RESULTS_DIR, "phase9b_medicine_results.json"), orient="records", indent=4)
    
    print(f"\nOCR REGIONS:\n{len(df_ocr)}")
    print(f"\nMEDICINE CANDIDATES:\n{len(df_results[~df_results['status'].isin(['EMPTY', 'REPETITIVE_OUTPUT', 'SUSPICIOUS'])])}")
    print(f"\nMATCHED:\n{stat_matched}")
    print(f"\nMATCHED WITH REVIEW:\n{stat_review}")
    print(f"\nNO CONFIDENT MATCH:\n{stat_no_match}")
    
    print("\n------------------------------------------------------------")
    print("DATASET AGREEMENT")
    print(f"\n3/3:\n{stat_agree_3}")
    print(f"\n2/3:\n{stat_agree_2}")
    print(f"\n1/3:\n{stat_agree_1}")
    print(f"\n0/3:\n{stat_agree_0}")
    print("\n------------------------------------------------------------")
    
    # Print representative example
    print("Representative examples:")
    for res in results:
        if res["status"] == "MATCHED":
            print(f"\nRAW OCR:\n{res['raw_ocr']}")
            print(f"CANDIDATE:\n{res['medicine_candidate']}")
            print(f"MATCH:\n{res['matched_medicine']}")
            print(f"SCORE:\n{res['similarity_score']}")
            print(f"DATASET AGREEMENT:\n{res['dataset_agreement_count']}/3")
            print(f"STATUS:\n{res['status']}")
            break

if __name__ == "__main__":
    main()
