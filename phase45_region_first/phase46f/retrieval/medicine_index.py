"""
Phase 46F Medicine Retrieval Index Module
Multi-Dimensional Forensic Component Scoring, Tie Detection & Normalization Engine
"""
import pandas as pd
import numpy as np
import re
import time
from difflib import SequenceMatcher
from typing import Dict, Any, List

DOSAGE_FORMS = ["tablet", "tab", "capsule", "cap", "injection", "inj", "syrup", "syr", "ointment", "oint", "solution", "soln", "gel", "drop", "cream"]
ROUTES = ["oral", "topical", "intravenous", "iv", "intramuscular", "im", "ophthalmic", "nasal", "inhalation"]

def clean_medicine_query(query_str: str) -> str:
    if not query_str:
        return ""
    txt = query_str.strip().lower()
    # Remove leading/trailing non-alphanumeric noise symbols except dots/hyphens
    txt = re.sub(r'^[^\w\s]+|[^\w\s]+$', '', txt)
    txt = re.sub(r'\s+', ' ', txt)
    return txt.strip()

def extract_numbers(txt: str) -> List[str]:
    return re.findall(r'\b\d+(?:\.\d+)?\b', txt)

def extract_forms(txt: str) -> List[str]:
    found = []
    for f in DOSAGE_FORMS:
        if re.search(r'\b' + f + r'\b', txt.lower()):
            found.append(f)
    return found

def compute_ngram_similarity(s1: str, s2: str, n_vals: List[int] = [2, 3]) -> float:
    if not s1 or not s2:
        return 0.0
    scores = []
    for n in n_vals:
        ng1 = set(s1[i:i+n] for i in range(len(s1) - n + 1))
        ng2 = set(s2[i:i+n] for i in range(len(s2) - n + 1))
        if ng1 and ng2:
            scores.append(len(ng1.intersection(ng2)) / float(len(ng1.union(ng2))))
    return round(sum(scores) / float(len(scores)), 4) if scores else 0.0

class MedicineIndex:
    def __init__(self, kb_path: str = "phase45_region_first/phase46e/data/manifests/evidence_enriched_medicine_kb_v3.csv"):
        self.kb_path = kb_path
        self.df = None
        self.brand_exact_map = {}
        self.generic_exact_map = {}
        self.token_to_rows = {}
        self.kb_records = []
        self.load_ms = 0.0
        self._load_and_index()

    def _load_and_index(self):
        t0 = time.time()
        if pd.io.common.file_exists(self.kb_path):
            self.df = pd.read_csv(self.kb_path)
            self.kb_records = self.df.to_dict(orient="records")
            
            for idx, rec in enumerate(self.kb_records):
                norm_brand = str(rec.get("normalized_brand_name", "")).strip().lower()
                norm_generic = str(rec.get("normalized_generic_name", "")).strip().lower()

                if norm_brand:
                    if norm_brand not in self.brand_exact_map:
                        self.brand_exact_map[norm_brand] = rec
                    tokens = re.findall(r'\b[a-z0-9]{3,}\b', norm_brand)
                    for tok in tokens:
                        if tok not in self.token_to_rows:
                            self.token_to_rows[tok] = []
                        self.token_to_rows[tok].append(rec)

                if norm_generic:
                    if norm_generic not in self.generic_exact_map:
                        self.generic_exact_map[norm_generic] = rec
                    tokens = re.findall(r'\b[a-z0-9]{3,}\b', norm_generic)
                    for tok in tokens:
                        if tok not in self.token_to_rows:
                            self.token_to_rows[tok] = []
                        self.token_to_rows[tok].append(rec)
        else:
            self.df = pd.DataFrame()
            self.kb_records = []
            
        self.load_ms = round((time.time() - t0) * 1000, 2)

    def search_medicine(self, ocr_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        cleaned_query = clean_medicine_query(ocr_text)
        if not self.kb_records or not cleaned_query:
            return []

        query_tokens = set(re.findall(r'\b[a-z0-9]{2,}\b', cleaned_query))
        if not query_tokens:
            return []

        query_nums = extract_numbers(cleaned_query)
        query_forms = extract_forms(cleaned_query)

        candidate_records = set()
        for tok in query_tokens:
            if len(tok) >= 3 and tok in self.token_to_rows:
                for rec in self.token_to_rows[tok]:
                    candidate_records.add(id(rec))

        # Fallback to all records if token lookup yields no candidates
        search_set = [r for r in self.kb_records if id(r) in candidate_records] if candidate_records else self.kb_records[:1000]

        scored_results = []

        for rec in search_set:
            norm_brand = str(rec.get("normalized_brand_name", "")).strip().lower()
            norm_generic = str(rec.get("normalized_generic_name", "")).strip().lower()

            exact_match_score = 1.0 if (norm_brand == cleaned_query or norm_generic == cleaned_query) else 0.0
            
            # String & N-gram similarities
            brand_sim = round(SequenceMatcher(None, cleaned_query, norm_brand).ratio(), 4) if norm_brand else 0.0
            generic_sim = round(SequenceMatcher(None, cleaned_query, norm_generic).ratio(), 4) if norm_generic else 0.0
            ngram_sim = compute_ngram_similarity(cleaned_query, norm_brand)

            # Token overlap similarity
            brand_toks = set(re.findall(r'\b[a-z0-9]{2,}\b', norm_brand))
            generic_toks = set(re.findall(r'\b[a-z0-9]{2,}\b', norm_generic))
            all_cand_toks = brand_toks.union(generic_toks)

            if all_cand_toks:
                token_sim = round(len(query_tokens.intersection(all_cand_toks)) / float(len(all_cand_toks)), 4)
            else:
                token_sim = 0.0

            # Strength / Number similarity
            cand_nums = extract_numbers(norm_brand + " " + norm_generic + " " + str(rec.get("dosage_form", "")))
            if query_nums and cand_nums:
                num_overlap = set(query_nums).intersection(set(cand_nums))
                strength_sim = 1.0 if num_overlap else 0.0
            elif query_nums and not cand_nums:
                strength_sim = 0.0
            else:
                strength_sim = "NOT_AVAILABLE"

            # Dosage form similarity
            cand_forms = extract_forms(str(rec.get("dosage_form", "")) + " " + norm_brand)
            if query_forms and cand_forms:
                form_overlap = set(query_forms).intersection(set(cand_forms))
                dosage_form_sim = 1.0 if form_overlap else 0.0
            elif query_forms and not cand_forms:
                dosage_form_sim = 0.0
            else:
                dosage_form_sim = "NOT_AVAILABLE"

            # Route similarity
            route_sim = "NOT_AVAILABLE"
            composition_sim = generic_sim

            # Weighted final composite score
            if exact_match_score == 1.0:
                final_score = 1.0
            else:
                base_sim = max(brand_sim, generic_sim, token_sim * 0.85, ngram_sim * 0.90)
                # Apply strength penalty if numbers conflict
                if strength_sim == 0.0:
                    base_sim *= 0.60
                elif strength_sim == 1.0:
                    base_sim = min(1.0, base_sim + 0.15)
                final_score = round(base_sim, 4)

            if final_score >= 0.20:
                res_rec = dict(rec)
                res_rec["match_score"] = final_score
                res_rec["component_scores"] = {
                    "exact_match_score": exact_match_score,
                    "character_ngram_similarity": ngram_sim,
                    "token_similarity": token_sim,
                    "brand_similarity": brand_sim,
                    "generic_similarity": generic_sim,
                    "composition_similarity": composition_sim,
                    "strength_similarity": strength_sim,
                    "dosage_form_similarity": dosage_form_sim,
                    "route_similarity": route_sim,
                    "final_score": final_score
                }
                scored_results.append(res_rec)

        scored_results.sort(key=lambda x: x["match_score"], reverse=True)
        top_results = scored_results[:top_k]

        # Forensic Tie Detection
        if len(top_results) > 1:
            top_score = top_results[0]["match_score"]
            for i, r in enumerate(top_results):
                r["is_tie"] = (abs(r["match_score"] - top_score) < 0.0001) if i > 0 else (abs(top_results[1]["match_score"] - top_score) < 0.0001)
                r["ranking_status"] = "TIE" if r["is_tie"] else "DISTINCT"

        return top_results
