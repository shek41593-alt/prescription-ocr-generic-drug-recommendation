from rapidfuzz import process, fuzz

def validate_and_match_catalog(medication_name: str, drug_catalog_df, threshold: float = 80.0):
    """
    Safely matches extracted medicines against the 253k drug catalog.
    Strictly forbids fallback defaults if similarity is low.
    """
    names_pool = drug_catalog_df["brand_name"].dropna().tolist()
    match = process.extractOne(medication_name, names_pool, scorer=fuzz.token_sort_ratio)
    
    if not match or match[1] < threshold:
        return {
            "matched": False,
            "status": "NEEDS_PHARMACIST_CONFIRMATION",
            "medicine_name": medication_name,
            "mrp": None
        }
        
    matched_row = drug_catalog_df[drug_catalog_df["brand_name"] == match[0]].iloc[0]
    return {
        "matched": True,
        "status": "VERIFIED",
        "medicine_name": matched_row["brand_name"],
        "generic_name": matched_row.get("generic_composition"),
        "mrp": float(matched_row.get("mrp", 0.0))
    }
