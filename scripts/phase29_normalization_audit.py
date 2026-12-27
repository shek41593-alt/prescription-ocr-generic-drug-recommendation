def audit_normalization_levels(val_a, val_b, field_type="generic"):
    """
    Compares field values across Level 1 (Exact), Level 2 (Canonical), Level 3 (Semantic).
    """
    str_a = str(val_a).strip()
    str_b = str(val_b).strip()

    # Level 1: Exact
    exact = (str_a == str_b)

    # Level 2: Canonical
    canon_a = str_a.lower().replace(" ", "").replace("-", "").replace("gm", "g")
    canon_b = str_b.lower().replace(" ", "").replace("-", "").replace("gm", "g")
    canonical = (canon_a == canon_b)

    # Level 3: Semantic
    semantic = canonical
    if field_type == "frequency":
        if (str_a.upper() in ("1-0-1", "BD", "BID") and str_b.upper() in ("1-0-1", "BD", "BID")):
            semantic = True
        elif (str_a.upper() in ("1-0-0", "OD") and str_b.upper() in ("1-0-0", "OD")):
            semantic = True

    return {
        "exact_match": exact,
        "normalized_match": canonical,
        "semantic_match": semantic
    }
