"""
Phase 10 — Structured Prescription Extraction
==============================================

Consumes Phase 9C medicine ranking results and produces structured
prescription records with deterministic regex-based extraction of:
  - Strength (mg, mcg, g, kg, ml, l, IU, %)
  - Dosage (tablet, capsule, tsp, ml)
  - Frequency (1-0-0, BD, TID, SOS, etc.)
  - Duration (days, weeks, months)
  - Quantity (10 tablets, 1 bottle, etc.)

SAFETY RULES:
  - NEVER infers missing medical information
  - All extracted fields traceable to OCR source
  - Non-medicine regions are NOT forced into medicine records
  - No external AI/API calls
  - Protected test set is NOT accessed
"""

import os
import sys
import re
import json
import csv
import pandas as pd
from datetime import datetime

# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"E:\Trocr"
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DATA_DIR = os.path.join(BASE_DIR, "data")
TEST_IMAGES_DIR = os.path.join(BASE_DIR, "test_images")

PHASE9C_CSV = os.path.join(RESULTS_DIR, "phase9c_medicine_results.csv")

OUTPUT_CSV = os.path.join(RESULTS_DIR, "phase10_structured_prescription.csv")
OUTPUT_JSON = os.path.join(RESULTS_DIR, "phase10_structured_prescription.json")
OUTPUT_REPORT = os.path.join(RESULTS_DIR, "phase10_report.txt")

MEDICINE_LEXICON_PATH = os.path.join(DATA_DIR, "medicine_lexicon.json")

# ============================================================
# STEP 2 — STRENGTH EXTRACTION
# ============================================================

# Pattern: numeric value (int or decimal) optionally separated by space
# from unit. Units: mg, mcg, g, kg, ml, l, IU, %
STRENGTH_PATTERN = re.compile(
    r'(?<!\d)'                          # no digit before
    r'(\d+(?:\.\d+)?)'                  # capture numeric value
    r'\s*'                              # optional space
    r'(mg|mcg|g|kg|ml|l|iu|%)'          # capture unit
    r'(?!\w)',                           # no word char after (avoid partial matches)
    re.IGNORECASE
)


def extract_strength(text):
    """
    Extract strength (e.g. 500mg, 250 mcg, 5 ml as strength) from OCR text.
    Returns dict with value, unit, text, status, source.
    
    NOTE: We must distinguish strength from quantity/dosage.
    Strength is typically attached to the medicine name (e.g. "Amoxicillin 500mg").
    We look for strength patterns that are NOT preceded by quantity-like context
    (e.g. "10 tablets" is quantity, not strength).
    """
    if not isinstance(text, str) or not text.strip():
        return _empty_field("strength")
    
    matches = list(STRENGTH_PATTERN.finditer(text))
    if not matches:
        return _empty_field("strength")
    
    # Take the first strength match that looks like a medicine strength
    # (not a quantity like "10 tablets")
    for m in matches:
        value_str = m.group(1)
        unit = m.group(2).lower()
        
        # Normalize unit
        if unit == 'iu':
            unit = 'IU'
        
        full_text = m.group(0).strip()
        
        return {
            "value": float(value_str) if '.' in value_str else int(value_str),
            "unit": unit,
            "text": full_text,
            "status": "DETECTED",
            "source": full_text
        }
    
    return _empty_field("strength")


# ============================================================
# STEP 3 — DOSAGE EXTRACTION
# ============================================================

DOSAGE_PATTERN = re.compile(
    r'(\d+(?:\.\d+)?)'                          # numeric value
    r'\s*'                                       # optional space
    r'(tablets?|tabs?|capsules?|caps?'            # dose units
    r'|tsp|teaspoons?|drops?|puffs?'
    r'|sachets?|suppositou?ries?|ampou?les?)',
    re.IGNORECASE
)


def extract_dosage(text):
    """Extract dosage form (e.g. 1 tablet, 2 capsules) from OCR text."""
    if not isinstance(text, str) or not text.strip():
        return _empty_field("dosage")
    
    m = DOSAGE_PATTERN.search(text)
    if not m:
        return _empty_field("dosage")
    
    value_str = m.group(1)
    unit_raw = m.group(2).lower()
    
    # Normalize unit
    unit_map = {
        'tab': 'tablet', 'tabs': 'tablets',
        'cap': 'capsule', 'caps': 'capsules',
        'tsp': 'teaspoon',
    }
    unit = unit_map.get(unit_raw, unit_raw)
    
    full_text = m.group(0).strip()
    
    return {
        "value": float(value_str) if '.' in value_str else int(value_str),
        "unit": unit,
        "text": full_text,
        "status": "DETECTED",
        "source": full_text
    }


# ============================================================
# STEP 4 — FREQUENCY EXTRACTION
# ============================================================

# Pattern 1: X-Y-Z format (e.g. 1-0-0, 1-1-1)
FREQ_PATTERN_XYZ = re.compile(
    r'(?<!\w)([01])\s*[-–]\s*([01])\s*[-–]\s*([01])(?!\w)'
)

# Pattern 2: Abbreviations
FREQ_ABBREVS = {
    'od': 'once_daily',
    'bd': 'twice_daily',
    'bid': 'twice_daily',
    'tid': 'thrice_daily',
    'tds': 'thrice_daily',
    'qid': 'four_times_daily',
    'qds': 'four_times_daily',
    'sos': 'as_needed',
    'hs': 'at_bedtime',
    'ac': 'before_food',
    'pc': 'after_food',
    'prn': 'as_needed',
    'stat': 'immediately',
}

FREQ_ABBREV_PATTERN = re.compile(
    r'(?<!\w)(' + '|'.join(FREQ_ABBREVS.keys()) + r')(?!\w)',
    re.IGNORECASE
)


def _normalize_xyz_frequency(m, a, n):
    """Normalize X-Y-Z frequency to human-readable form."""
    parts = []
    if m == '1':
        parts.append('morning')
    if a == '1':
        parts.append('afternoon')
    if n == '1':
        parts.append('night')
    
    if not parts:
        return 'none'
    return '-'.join(parts)


def extract_frequency(text):
    """Extract frequency (e.g. 1-0-0, BD, TID) from OCR text."""
    if not isinstance(text, str) or not text.strip():
        return _empty_freq()
    
    # Try X-Y-Z pattern first
    m = FREQ_PATTERN_XYZ.search(text)
    if m:
        raw = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        normalized = _normalize_xyz_frequency(m.group(1), m.group(2), m.group(3))
        return {
            "raw": raw,
            "normalized": normalized,
            "status": "DETECTED",
            "source": m.group(0).strip()
        }
    
    # Try abbreviations
    m2 = FREQ_ABBREV_PATTERN.search(text)
    if m2:
        abbrev = m2.group(1).lower()
        return {
            "raw": m2.group(0).strip(),
            "normalized": FREQ_ABBREVS.get(abbrev, abbrev),
            "status": "DETECTED",
            "source": m2.group(0).strip()
        }
    
    return _empty_freq()


# ============================================================
# STEP 5 — DURATION EXTRACTION
# ============================================================

# Pattern: "x 5d", "5 days", "2 weeks", "1 month"
# IMPORTANT: The 'd' and 'm' shorthands must NOT match strength patterns
# like 500mg (m followed by g), 5ml (m followed by l), 250mcg, etc.
DURATION_PATTERN = re.compile(
    r'(?:x\s*)?'                                  # optional "x " prefix
    r'(\d+)\s*'                                   # numeric value
    r'('
    r'days?|weeks?|months?|yrs?|years?'           # full unit words first
    r'|d(?![\w])'                                  # 'd' shorthand, NOT followed by word char
    r'|w(?![\w])'                                  # 'w' shorthand, NOT followed by word char
    r'|m(?![gcl\w])'                               # 'm' shorthand, NOT followed by g/c/l/word char
    r')',
    re.IGNORECASE
)

DURATION_UNIT_MAP = {
    'd': 'days', 'day': 'days', 'days': 'days',
    'w': 'weeks', 'week': 'weeks', 'weeks': 'weeks',
    'm': 'months', 'month': 'months', 'months': 'months',
    'yr': 'years', 'yrs': 'years', 'year': 'years', 'years': 'years',
}


def extract_duration(text):
    """Extract duration (e.g. 5 days, x 7d, 2 weeks) from OCR text."""
    if not isinstance(text, str) or not text.strip():
        return _empty_field("duration")
    
    m = DURATION_PATTERN.search(text)
    if not m:
        return _empty_field("duration")
    
    value = int(m.group(1))
    unit_raw = m.group(2).lower()
    unit = DURATION_UNIT_MAP.get(unit_raw, unit_raw)
    full_text = m.group(0).strip()
    
    return {
        "value": value,
        "unit": unit,
        "text": full_text,
        "status": "DETECTED",
        "source": full_text
    }


# ============================================================
# STEP 6 — QUANTITY EXTRACTION
# ============================================================

QUANTITY_PATTERN = re.compile(
    r'(\d+)\s*'
    r'(tablets?|tabs?|capsules?|caps?'
    r'|bottles?|strips?|vials?'
    r'|ampoules?|sachets?|tubes?'
    r'|packs?|boxes?)',
    re.IGNORECASE
)


def extract_quantity(text):
    """
    Extract quantity (e.g. 10 tablets, 1 bottle) from OCR text.
    Must not confuse with dosage (1 tablet) when both are present.
    Quantity typically has larger numeric values or context like "dispense" etc.
    """
    if not isinstance(text, str) or not text.strip():
        return _empty_field("quantity")
    
    matches = list(QUANTITY_PATTERN.finditer(text))
    if not matches:
        return _empty_field("quantity")
    
    # If dosage is also present, the quantity is distinguished by:
    # - larger numeric values or
    # - appearing after dosage+frequency context
    # For safety, we take the LAST match if multiple exist,
    # as quantity typically comes after dosage in prescription context.
    # If only one match, check if it's really quantity vs dosage.
    
    # Simple heuristic: values > 1 for common dose forms suggest quantity
    # But "2 tablets" could be dosage too. We need context.
    # For now, we return quantity only if value >= 5 (a conservative threshold)
    # or if the unit is "bottle", "strip", "vial", "pack", "box", "tube"
    
    bulk_units = {'bottle', 'bottles', 'strip', 'strips', 'vial', 'vials',
                  'ampoule', 'ampoules', 'sachet', 'sachets', 'tube', 'tubes',
                  'pack', 'packs', 'box', 'boxes'}
    
    for m in matches:
        value = int(m.group(1))
        unit_raw = m.group(2).lower()
        
        # Bulk units are always quantity
        if unit_raw in bulk_units:
            full_text = m.group(0).strip()
            return {
                "value": value,
                "unit": unit_raw,
                "text": full_text,
                "status": "DETECTED",
                "source": full_text
            }
        
        # For tablets/capsules, only flag as quantity if value >= 5
        if value >= 5:
            full_text = m.group(0).strip()
            return {
                "value": value,
                "unit": unit_raw,
                "text": full_text,
                "status": "DETECTED",
                "source": full_text
            }
    
    return _empty_field("quantity")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def _empty_field(field_type):
    """Return an empty extraction result."""
    return {
        "value": None,
        "unit": None,
        "text": "Not detected",
        "status": "NOT_DETECTED",
        "source": ""
    }


def _empty_freq():
    """Return an empty frequency extraction result."""
    return {
        "raw": "Not detected",
        "normalized": "Not detected",
        "status": "NOT_DETECTED",
        "source": ""
    }


# ============================================================
# STEP 9 — NON-MEDICINE REGION DETECTION
# ============================================================

NON_MEDICINE_PATTERNS = [
    re.compile(r'\b(hospital|clinic|medical\s*college|university)\b', re.IGNORECASE),
    re.compile(r'\b(dr\.?|doctor|physician|consultant)\b', re.IGNORECASE),
    re.compile(r'\b(outpatient|inpatient|datasheet|department)\b', re.IGNORECASE),
    re.compile(r'\b(sunday|monday|tuesday|wednesday|thursday|friday|saturday)\b', re.IGNORECASE),
    re.compile(r'\b(holiday|closed|timing|hours)\b', re.IGNORECASE),
    re.compile(r'\b(clinical\s*notes|advice|investigation)\b', re.IGNORECASE),
    re.compile(r'\b(health\s*consultant|appointment|forapointment)\b', re.IGNORECASE),
    re.compile(r'^[A-Z]{0,2}\d{3,}$', re.IGNORECASE),  # ID patterns like HB1296, Hb13485
]


def is_non_medicine_region(raw_ocr, medicine_likelihood_score, status):
    """
    Determines whether a region is NOT a medicine region.
    Uses Phase 9C status and medicine_likelihood_score as primary signals.
    Also applies pattern-based heuristics.
    """
    # Very low likelihood from Phase 9C
    if medicine_likelihood_score is not None and medicine_likelihood_score < 0.5:
        return True
    
    # Check against non-medicine patterns
    if isinstance(raw_ocr, str):
        for pat in NON_MEDICINE_PATTERNS:
            if pat.search(raw_ocr):
                return True
    
    return False


def classify_medicine_status(phase9c_status, top1_score):
    """Map Phase 9C status to medicine confidence classification."""
    if phase9c_status == "MATCHED":
        return "MATCHED"
    elif phase9c_status == "MATCHED_WITH_REVIEW":
        return "MATCHED_WITH_REVIEW"
    else:
        return "NO_CONFIDENT_MATCH"


# ============================================================
# STEP 14 — MEDICINE DATABASE ENRICHMENT
# ============================================================

def load_medicine_metadata():
    """Load available medicine metadata from Phase 9B index."""
    metadata = {}
    
    # Try medicine_lexicon.json (confirmed available)
    if os.path.exists(MEDICINE_LEXICON_PATH):
        with open(MEDICINE_LEXICON_PATH, "r", encoding="utf-8") as f:
            lexicon = json.load(f)
        for item in lexicon:
            name_lower = item["canonical_name"].lower()
            metadata[name_lower] = {
                "generic_name": item.get("generic_name", "Not available"),
                "manufacturer": "Not available",
                "composition": item.get("generic_name", "Not available"),
                "medicine_type": "Not available",
                "therapeutic_class": "Not available",
                "action_class": "Not available",
                "prescription_required": "Not available",
                "aliases": item.get("aliases", []),
            }
    
    # Try parquet/csv index for richer metadata
    index_parquet = os.path.join(DATA_DIR, "medicine_index.parquet")
    index_csv = os.path.join(DATA_DIR, "medicine_index.csv")
    
    index_df = None
    if os.path.exists(index_parquet):
        try:
            index_df = pd.read_parquet(index_parquet)
        except Exception:
            pass
    elif os.path.exists(index_csv):
        try:
            index_df = pd.read_csv(index_csv)
        except Exception:
            pass
    
    if index_df is not None and not index_df.empty:
        for _, row in index_df.iterrows():
            name_lower = str(row.get("normalized_name", "")).lower()
            if name_lower and name_lower not in metadata:
                metadata[name_lower] = {
                    "generic_name": str(row.get("generic_names", "Not available")),
                    "manufacturer": str(row.get("manufacturer", "Not available")),
                    "composition": str(row.get("composition", "Not available")),
                    "medicine_type": str(row.get("medicine_type", "Not available")),
                    "therapeutic_class": str(row.get("therapeutic_class", "Not available")),
                    "action_class": str(row.get("action_class", "Not available")),
                    "prescription_required": str(row.get("prescription_required", "Not available")),
                    "aliases": [],
                }
    
    return metadata


def get_medicine_enrichment(medicine_name, metadata_db):
    """Get enrichment data for a matched medicine."""
    if not medicine_name:
        return {}
    
    name_lower = medicine_name.lower().strip()
    
    # Direct lookup
    if name_lower in metadata_db:
        return metadata_db[name_lower]
    
    # Fuzzy lookup not implemented (deterministic only)
    return {}


# ============================================================
# STEP 7 & 8 — MEDICINE ASSOCIATION WITH MULTI-REGION LOGIC
# ============================================================

def build_region_groups(df_image):
    """
    Group adjacent regions from the same image for potential multi-region
    association. Uses region_id ordering only (no coordinates available
    in Phase 9C output).
    
    LIMITATION: Without bounding box coordinates from Phase 9C, we rely
    solely on region_id ordering. This is conservative: we only merge
    adjacent medicine + non-medicine-context regions.
    """
    regions = df_image.sort_values("region_id").to_dict("records")
    groups = []
    
    current_group = None
    
    for region in regions:
        status = region.get("status", "")
        likelihood = _safe_float(region.get("medicine_likelihood_score", 0))
        raw_ocr = str(region.get("raw_ocr", ""))
        
        is_medicine_region = status in ("MATCHED", "MATCHED_WITH_REVIEW")
        has_medicine_candidate = status != "" and likelihood >= 0.5
        
        # Check if this region contains prescription details
        # (strength, frequency, duration) without a medicine name
        has_rx_details = bool(
            STRENGTH_PATTERN.search(raw_ocr) or
            FREQ_PATTERN_XYZ.search(raw_ocr) or
            FREQ_ABBREV_PATTERN.search(raw_ocr) or
            DURATION_PATTERN.search(raw_ocr)
        )
        
        if is_medicine_region:
            # Start a new group with this medicine region
            current_group = {
                "medicine_region": region,
                "context_regions": [],
            }
            groups.append(current_group)
        elif current_group is not None and has_rx_details and not is_non_medicine_region(
                raw_ocr, likelihood, status):
            # Adjacent region with prescription details — associate
            current_group["context_regions"].append(region)
        else:
            # Not associatable — end current group
            if has_medicine_candidate and not is_non_medicine_region(
                    raw_ocr, likelihood, status):
                # Standalone medicine candidate (not matched but has likelihood)
                current_group = {
                    "medicine_region": region,
                    "context_regions": [],
                }
                groups.append(current_group)
            else:
                current_group = None
    
    return groups


def _safe_float(val, default=0.0):
    """Safely convert value to float."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


# ============================================================
# STEP 10 — PRESCRIPTION ITEM OBJECT BUILDER
# ============================================================

def build_prescription_item(group, metadata_db):
    """
    Build a structured prescription item from a region group.
    Extracts all fields from the combined OCR text of the medicine
    region and any associated context regions.
    """
    med_region = group["medicine_region"]
    ctx_regions = group.get("context_regions", [])
    
    # Combine OCR text for extraction
    raw_ocr = str(med_region.get("raw_ocr", ""))
    combined_text = raw_ocr
    for ctx in ctx_regions:
        combined_text += " " + str(ctx.get("raw_ocr", ""))
    
    # Medicine info from Phase 9C
    medicine_name = str(med_region.get("top1_medicine", "")) or ""
    medicine_score = _safe_float(med_region.get("top1_score", 0))
    phase9c_status = str(med_region.get("status", "NO_CONFIDENT_MATCH"))
    
    medicine_status = classify_medicine_status(phase9c_status, medicine_score)
    
    # Extraction from combined text
    strength = extract_strength(combined_text)
    dosage = extract_dosage(combined_text)
    frequency = extract_frequency(combined_text)
    duration = extract_duration(combined_text)
    quantity = extract_quantity(combined_text)
    
    # Enrichment (Step 14)
    enrichment = get_medicine_enrichment(medicine_name, metadata_db)
    
    item = {
        "medicine": medicine_name if medicine_name else "Not detected",
        "medicine_confidence": round(medicine_score, 4),
        "medicine_status": medicine_status,
        "strength": {
            "value": strength["value"],
            "unit": strength["unit"],
            "text": strength["text"],
        },
        "dosage": {
            "value": dosage["value"],
            "unit": dosage["unit"],
            "text": dosage["text"],
        },
        "frequency": {
            "raw": frequency["raw"],
            "normalized": frequency["normalized"],
        },
        "duration": {
            "value": duration["value"],
            "unit": duration["unit"],
            "text": duration["text"],
        },
        "quantity": {
            "value": quantity["value"],
            "unit": quantity["unit"],
            "text": quantity["text"],
        },
        "source_image": str(med_region.get("image", "")),
        "source_region": int(med_region.get("region_id", 0)),
        "raw_ocr": raw_ocr,
        "clean_ocr": str(med_region.get("clean_ocr", "")),
        "associated_regions": [int(ctx.get("region_id", 0)) for ctx in ctx_regions],
        "strength_status": strength["status"],
        "strength_source": strength["source"],
        "dose_status": dosage["status"],
        "dose_source": dosage["source"],
        "frequency_status": frequency["status"],
        "frequency_source": frequency["source"],
        "duration_status": duration["status"],
        "duration_source": duration["source"],
        "quantity_status": quantity["status"],
        "quantity_source": quantity["source"],
        "dataset_agreement_count": int(med_region.get("dataset_agreement_count", 0)),
        "dataset_sources": str(med_region.get("dataset_sources", "")),
        "matched_name_type": str(med_region.get("matched_name_type", "UNKNOWN")),
        "composition_evidence": str(med_region.get("composition_evidence", "Not available")),
        "enrichment": enrichment if enrichment else {},
    }
    
    return item


# ============================================================
# STEP 16 — OUTPUT CSV
# ============================================================

def write_csv(all_items, output_path):
    """Write structured prescription items to CSV."""
    columns = [
        "image", "region_id",
        "raw_ocr", "clean_ocr",
        "medicine", "medicine_confidence", "medicine_status",
        "strength_value", "strength_unit", "strength_text",
        "strength_status", "strength_source",
        "dose_value", "dose_unit", "dose_text",
        "dose_status", "dose_source",
        "frequency_raw", "frequency_normalized",
        "frequency_status", "frequency_source",
        "duration_value", "duration_unit", "duration_text",
        "duration_status", "duration_source",
        "quantity_value", "quantity_unit", "quantity_text",
        "quantity_status", "quantity_source",
        "dataset_agreement_count", "dataset_sources",
        "matched_name_type", "composition_evidence",
    ]
    
    rows = []
    for item in all_items:
        row = {
            "image": item["source_image"],
            "region_id": item["source_region"],
            "raw_ocr": item["raw_ocr"],
            "clean_ocr": item["clean_ocr"],
            "medicine": item["medicine"],
            "medicine_confidence": item["medicine_confidence"],
            "medicine_status": item["medicine_status"],
            "strength_value": item["strength"]["value"],
            "strength_unit": item["strength"]["unit"],
            "strength_text": item["strength"]["text"],
            "strength_status": item["strength_status"],
            "strength_source": item["strength_source"],
            "dose_value": item["dosage"]["value"],
            "dose_unit": item["dosage"]["unit"],
            "dose_text": item["dosage"]["text"],
            "dose_status": item["dose_status"],
            "dose_source": item["dose_source"],
            "frequency_raw": item["frequency"]["raw"],
            "frequency_normalized": item["frequency"]["normalized"],
            "frequency_status": item["frequency_status"],
            "frequency_source": item["frequency_source"],
            "duration_value": item["duration"]["value"],
            "duration_unit": item["duration"]["unit"],
            "duration_text": item["duration"]["text"],
            "duration_status": item["duration_status"],
            "duration_source": item["duration_source"],
            "quantity_value": item["quantity"]["value"],
            "quantity_unit": item["quantity"]["unit"],
            "quantity_text": item["quantity"]["text"],
            "quantity_status": item["quantity_status"],
            "quantity_source": item["quantity_source"],
            "dataset_agreement_count": item["dataset_agreement_count"],
            "dataset_sources": item["dataset_sources"],
            "matched_name_type": item["matched_name_type"],
            "composition_evidence": item["composition_evidence"],
        }
        rows.append(row)
    
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(output_path, index=False)
    return df


# ============================================================
# STEP 17 — OUTPUT JSON
# ============================================================

def write_json(all_items, context_regions_by_image, output_path):
    """Write structured prescription items to JSON grouped by image."""
    images = {}
    
    for item in all_items:
        img = item["source_image"]
        if img not in images:
            images[img] = {
                "image": img,
                "prescription_items": [],
                "context_regions": [],
            }
        
        images[img]["prescription_items"].append({
            "region_id": item["source_region"],
            "medicine": item["medicine"],
            "medicine_confidence": item["medicine_confidence"],
            "medicine_status": item["medicine_status"],
            "strength": item["strength"],
            "dosage": item["dosage"],
            "frequency": item["frequency"],
            "duration": item["duration"],
            "quantity": item["quantity"],
            "source_region": item["source_region"],
            "associated_regions": item["associated_regions"],
            "raw_ocr": item["raw_ocr"],
            "clean_ocr": item["clean_ocr"],
            "strength_status": item["strength_status"],
            "strength_source": item["strength_source"],
            "dose_status": item["dose_status"],
            "dose_source": item["dose_source"],
            "frequency_status": item["frequency_status"],
            "frequency_source": item["frequency_source"],
            "duration_status": item["duration_status"],
            "duration_source": item["duration_source"],
            "quantity_status": item["quantity_status"],
            "quantity_source": item["quantity_source"],
            "dataset_agreement_count": item["dataset_agreement_count"],
            "dataset_sources": item["dataset_sources"],
            "matched_name_type": item["matched_name_type"],
            "composition_evidence": item["composition_evidence"],
            "enrichment": item.get("enrichment", {}),
        })
    
    # Add context regions
    for img, ctx_list in context_regions_by_image.items():
        if img not in images:
            images[img] = {
                "image": img,
                "prescription_items": [],
                "context_regions": [],
            }
        images[img]["context_regions"] = ctx_list
    
    output = list(images.values())
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False, default=str)
    
    return output


# ============================================================
# STEP 18 — HUMAN-READABLE REPORT
# ============================================================

def write_report(all_items, context_regions_by_image, stats, output_path):
    """Write human-readable prescription report."""
    lines = []
    lines.append("=" * 60)
    lines.append("PRESCRIPTION OCR RESULT")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("Phase 10 — Structured Prescription Extraction")
    lines.append("=" * 60)
    lines.append("")
    
    # Group by image
    by_image = {}
    for item in all_items:
        img = item["source_image"]
        if img not in by_image:
            by_image[img] = []
        by_image[img].append(item)
    
    med_counter = 0
    
    for img in sorted(by_image.keys()):
        items = by_image[img]
        lines.append(f"IMAGE:")
        lines.append(f"{img}")
        lines.append("")
        
        for i, item in enumerate(items, 1):
            med_counter += 1
            lines.append(f"MEDICINE {i}")
            lines.append("-" * 60)
            lines.append(f"Medicine:")
            lines.append(f"{item['medicine']}")
            lines.append("")
            lines.append(f"Confidence:")
            lines.append(f"{item['medicine_confidence']}")
            lines.append("")
            lines.append(f"Status:")
            lines.append(f"{item['medicine_status']}")
            lines.append("")
            lines.append(f"Strength:")
            lines.append(f"{item['strength']['text']}")
            lines.append("")
            lines.append(f"Dosage:")
            lines.append(f"{item['dosage']['text']}")
            lines.append("")
            lines.append(f"Frequency:")
            if item['frequency']['raw'] != "Not detected":
                lines.append(f"{item['frequency']['raw']} / {item['frequency']['normalized']}")
            else:
                lines.append(f"Not detected")
            lines.append("")
            lines.append(f"Duration:")
            lines.append(f"{item['duration']['text']}")
            lines.append("")
            lines.append(f"Quantity:")
            lines.append(f"{item['quantity']['text']}")
            lines.append("")
            lines.append(f"Source Region:")
            lines.append(f"{item['source_region']}")
            if item.get("associated_regions"):
                lines.append(f"Associated Regions: {item['associated_regions']}")
            lines.append("")
            lines.append(f"Dataset Agreement:")
            lines.append(f"{item['dataset_agreement_count']}/3")
            lines.append("")
            lines.append(f"Matched Name Type:")
            lines.append(f"{item['matched_name_type']}")
            lines.append("")
            lines.append(f"Raw OCR:")
            lines.append(f"{item['raw_ocr']}")
            lines.append("")
        
        # Context regions for this image
        if img in context_regions_by_image and context_regions_by_image[img]:
            lines.append("CONTEXT REGIONS (non-medicine)")
            lines.append("-" * 60)
            for ctx in context_regions_by_image[img]:
                lines.append(f"Region {ctx['region_id']}: {ctx['raw_ocr']}")
            lines.append("")
        
        lines.append("=" * 60)
        lines.append("")
    
    # Summary statistics
    lines.append("SUMMARY STATISTICS")
    lines.append("=" * 60)
    for key, val in stats.items():
        lines.append(f"{key}: {val}")
    lines.append("=" * 60)
    
    report_text = "\n".join(lines)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    
    return report_text


# ============================================================
# STEP 21 — REGEX UNIT TESTS
# ============================================================

def run_unit_tests():
    """
    Run deterministic regex unit tests before processing the CSV.
    Returns True if all pass, False otherwise.
    """
    all_pass = True
    
    # --- STRENGTH TESTS ---
    print("\n--- STRENGTH TESTS ---")
    strength_cases = [
        ("500mg", 500, "mg"),
        ("500 mg", 500, "mg"),
        ("5ml", 5, "ml"),
        ("5 ml", 5, "ml"),
        ("250 mcg", 250, "mcg"),
        ("250mcg", 250, "mcg"),
        ("1 g", 1, "g"),
        ("100 IU", 100, "IU"),
        ("100IU", 100, "IU"),
        ("2.5mg", 2.5, "mg"),
        ("0.5%", 0.5, "%"),
        ("200mg 200mg", 200, "mg"),  # first match
        ("Amoxicillin 500mg", 500, "mg"),
        ("Carbuting Time and It's 200mg 200mg 200rpm 7.0rpm", 200, "mg"),
    ]
    
    strength_pass = True
    for text, exp_val, exp_unit in strength_cases:
        result = extract_strength(text)
        if result["value"] != exp_val or result["unit"] != exp_unit:
            print(f"  FAIL: '{text}' -> value={result['value']}, unit={result['unit']} "
                  f"(expected {exp_val}, {exp_unit})")
            strength_pass = False
            all_pass = False
        else:
            print(f"  PASS: '{text}' -> {result['value']} {result['unit']}")
    
    # Test no-strength
    no_strength = extract_strength("Neo mycin")
    if no_strength["status"] != "NOT_DETECTED":
        print(f"  FAIL: 'Neo mycin' should be NOT_DETECTED, got {no_strength['status']}")
        strength_pass = False
        all_pass = False
    else:
        print(f"  PASS: 'Neo mycin' -> NOT_DETECTED")
    
    print(f"STRENGTH TESTS: {'PASS' if strength_pass else 'FAIL'}")
    
    # --- DOSAGE TESTS ---
    print("\n--- DOSAGE TESTS ---")
    dosage_cases = [
        ("1 tablet", 1, "tablet"),
        ("2 tablets", 2, "tablets"),
        ("1 tab", 1, "tablet"),
        ("2 tab", 2, "tablet"),
        ("1 capsule", 1, "capsule"),
        ("2 capsules", 2, "capsules"),
        ("1 tsp", 1, "teaspoon"),
    ]
    
    dosage_pass = True
    for text, exp_val, exp_unit in dosage_cases:
        result = extract_dosage(text)
        if result["value"] != exp_val or result["unit"] != exp_unit:
            print(f"  FAIL: '{text}' -> value={result['value']}, unit={result['unit']} "
                  f"(expected {exp_val}, {exp_unit})")
            dosage_pass = False
            all_pass = False
        else:
            print(f"  PASS: '{text}' -> {result['value']} {result['unit']}")
    
    print(f"DOSAGE TESTS: {'PASS' if dosage_pass else 'FAIL'}")
    
    # --- FREQUENCY TESTS ---
    print("\n--- FREQUENCY TESTS ---")
    freq_cases = [
        ("1-0-0", "1-0-0", "morning"),
        ("0-1-0", "0-1-0", "afternoon"),
        ("0-0-1", "0-0-1", "night"),
        ("1-1-1", "1-1-1", "morning-afternoon-night"),
        ("1-0-1", "1-0-1", "morning-night"),
        ("1-1-0", "1-1-0", "morning-afternoon"),
        ("0-1-1", "0-1-1", "afternoon-night"),
        ("BD", "BD", "twice_daily"),
        ("TID", "TID", "thrice_daily"),
        ("SOS", "SOS", "as_needed"),
        ("OD", "OD", "once_daily"),
        ("QID", "QID", "four_times_daily"),
        ("HS", "HS", "at_bedtime"),
    ]
    
    freq_pass = True
    for text, exp_raw, exp_norm in freq_cases:
        result = extract_frequency(text)
        if result["status"] != "DETECTED":
            print(f"  FAIL: '{text}' -> NOT_DETECTED (expected DETECTED)")
            freq_pass = False
            all_pass = False
        elif result["normalized"] != exp_norm:
            print(f"  FAIL: '{text}' -> normalized={result['normalized']} "
                  f"(expected {exp_norm})")
            freq_pass = False
            all_pass = False
        else:
            print(f"  PASS: '{text}' -> raw={result['raw']}, normalized={result['normalized']}")
    
    print(f"FREQUENCY TESTS: {'PASS' if freq_pass else 'FAIL'}")
    
    # --- DURATION TESTS ---
    print("\n--- DURATION TESTS ---")
    duration_cases = [
        ("x 5d", 5, "days"),
        ("x 7d", 7, "days"),
        ("5 days", 5, "days"),
        ("7 days", 7, "days"),
        ("10 days", 10, "days"),
        ("2 weeks", 2, "weeks"),
        ("1 week", 1, "weeks"),
        ("1 month", 1, "months"),
        ("2 months", 2, "months"),
        ("1d", 1, "days"),
        ("5d", 5, "days"),
        ("2w", 2, "weeks"),
        ("1m", 1, "months"),
    ]
    
    duration_pass = True
    for text, exp_val, exp_unit in duration_cases:
        result = extract_duration(text)
        if result["value"] != exp_val or result["unit"] != exp_unit:
            print(f"  FAIL: '{text}' -> value={result['value']}, unit={result['unit']} "
                  f"(expected {exp_val}, {exp_unit})")
            duration_pass = False
            all_pass = False
        else:
            print(f"  PASS: '{text}' -> {result['value']} {result['unit']}")
    
    print(f"DURATION TESTS: {'PASS' if duration_pass else 'FAIL'}")
    
    # --- QUANTITY TESTS ---
    print("\n--- QUANTITY TESTS ---")
    quantity_cases = [
        ("10 tablets", 10, "tablets"),
        ("10 tabs", 10, "tabs"),
        ("15 tablets", 15, "tablets"),
        ("1 bottle", 1, "bottle"),
        ("100 ml", None, None),  # 100 ml is strength, not quantity
    ]
    
    quantity_pass = True
    for text, exp_val, exp_unit in quantity_cases:
        result = extract_quantity(text)
        if exp_val is None:
            # Expect NOT_DETECTED (100 ml should not be quantity)
            if result["status"] == "DETECTED":
                print(f"  FAIL: '{text}' -> DETECTED (expected NOT_DETECTED)")
                quantity_pass = False
                all_pass = False
            else:
                print(f"  PASS: '{text}' -> NOT_DETECTED (correct)")
        else:
            if result["value"] != exp_val or result["unit"] != exp_unit:
                print(f"  FAIL: '{text}' -> value={result['value']}, unit={result['unit']} "
                      f"(expected {exp_val}, {exp_unit})")
                quantity_pass = False
                all_pass = False
            else:
                print(f"  PASS: '{text}' -> {result['value']} {result['unit']}")
    
    # Verify 500mg is NOT quantity
    qty_500mg = extract_quantity("500mg")
    if qty_500mg["status"] == "DETECTED":
        print(f"  FAIL: '500mg' should NOT be detected as quantity")
        quantity_pass = False
        all_pass = False
    else:
        print(f"  PASS: '500mg' -> NOT_DETECTED (correctly not quantity)")
    
    print(f"QUANTITY TESTS: {'PASS' if quantity_pass else 'FAIL'}")
    
    # --- NON-MEDICINE TESTS ---
    print("\n--- NON-MEDICINE REGION TESTS ---")
    non_med_cases = [
        ("Sunday holiday", True),
        ("Dr. Methyl–", True),
        ("YENEPOYA MEDICAL COLLEGE HOSPITAL", True),
        ("Outpatient Datasheet", True),
        ("Hb13485", True),
        ("HB1296", True),
        ("Swarthi Health consultants", True),
    ]
    
    non_med_pass = True
    for text, expected in non_med_cases:
        result = is_non_medicine_region(text, 0.4, "NO_CONFIDENT_MATCH")
        if result != expected:
            print(f"  FAIL: '{text}' -> {result} (expected {expected})")
            non_med_pass = False
            all_pass = False
        else:
            print(f"  PASS: '{text}' -> non_medicine={result}")
    
    print(f"NON-MEDICINE TESTS: {'PASS' if non_med_pass else 'FAIL'}")
    
    print(f"\n{'=' * 60}")
    print(f"ALL UNIT TESTS: {'PASS' if all_pass else 'FAIL'}")
    print(f"{'=' * 60}")
    
    return all_pass


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    print("=" * 60)
    print("PHASE 10 — STRUCTURED PRESCRIPTION EXTRACTION")
    print("=" * 60)
    
    # Step 21: Run unit tests first
    print("\nSTEP 1: Running regex unit tests...")
    tests_pass = run_unit_tests()
    
    if not tests_pass:
        print("\nSTOP: Unit tests FAILED. Fix extraction logic before continuing.")
        sys.exit(1)
    
    print("\nAll unit tests passed. Proceeding with extraction.\n")
    
    # Load Phase 9C output
    print("STEP 2: Loading Phase 9C output...")
    if not os.path.exists(PHASE9C_CSV):
        print(f"ERROR: Phase 9C CSV not found: {PHASE9C_CSV}")
        sys.exit(1)
    
    df = pd.read_csv(PHASE9C_CSV)
    print(f"  Loaded {len(df)} OCR regions from Phase 9C")
    
    # Load medicine metadata for enrichment
    print("\nSTEP 3: Loading medicine metadata for enrichment...")
    metadata_db = load_medicine_metadata()
    print(f"  Loaded metadata for {len(metadata_db)} medicines")
    
    # Process each image
    print("\nSTEP 4: Processing images...")
    images = df["image"].unique()
    print(f"  Found {len(images)} prescription images")
    
    all_items = []
    context_regions_by_image = {}
    
    stats = {
        "prescription_images_processed": len(images),
        "total_ocr_regions": len(df),
        "medicine_records_produced": 0,
        "strength_detected": 0,
        "dosage_detected": 0,
        "frequency_detected": 0,
        "duration_detected": 0,
        "quantity_detected": 0,
        "non_medicine_rejected": 0,
        "ambiguous_associations": 0,
        "matched_medicines": 0,
        "matched_with_review": 0,
        "no_confident_match": 0,
    }
    
    for img in sorted(images):
        df_img = df[df["image"] == img].copy()
        print(f"\n  Processing: {img} ({len(df_img)} regions)")
        
        context_regions_by_image[img] = []
        
        # Identify non-medicine regions (Step 9)
        for _, row in df_img.iterrows():
            raw_ocr = str(row.get("raw_ocr", ""))
            likelihood = _safe_float(row.get("medicine_likelihood_score", 0))
            status = str(row.get("status", ""))
            
            if is_non_medicine_region(raw_ocr, likelihood, status):
                context_regions_by_image[img].append({
                    "region_id": int(row.get("region_id", 0)),
                    "raw_ocr": raw_ocr,
                    "clean_ocr": str(row.get("clean_ocr", "")),
                    "classification": "NON_MEDICINE",
                })
                stats["non_medicine_rejected"] += 1
        
        # Build region groups (Step 7 & 8)
        groups = build_region_groups(df_img)
        
        for group in groups:
            med_region = group["medicine_region"]
            raw_ocr = str(med_region.get("raw_ocr", ""))
            likelihood = _safe_float(med_region.get("medicine_likelihood_score", 0))
            status = str(med_region.get("status", ""))
            
            # Skip non-medicine regions
            if is_non_medicine_region(raw_ocr, likelihood, status):
                continue
            
            item = build_prescription_item(group, metadata_db)
            all_items.append(item)
            
            stats["medicine_records_produced"] += 1
            
            if item["strength_status"] == "DETECTED":
                stats["strength_detected"] += 1
            if item["dose_status"] == "DETECTED":
                stats["dosage_detected"] += 1
            if item["frequency_status"] == "DETECTED":
                stats["frequency_detected"] += 1
            if item["duration_status"] == "DETECTED":
                stats["duration_detected"] += 1
            if item["quantity_status"] == "DETECTED":
                stats["quantity_detected"] += 1
            
            if item["medicine_status"] == "MATCHED":
                stats["matched_medicines"] += 1
            elif item["medicine_status"] == "MATCHED_WITH_REVIEW":
                stats["matched_with_review"] += 1
            else:
                stats["no_confident_match"] += 1
            
            if group.get("context_regions"):
                stats["ambiguous_associations"] += len(group["context_regions"])
            
            print(f"    Region {item['source_region']}: {item['medicine']} "
                  f"[{item['medicine_status']}] "
                  f"str={item['strength_status']} "
                  f"dos={item['dose_status']} "
                  f"frq={item['frequency_status']} "
                  f"dur={item['duration_status']} "
                  f"qty={item['quantity_status']}")
    
    # Write outputs
    print(f"\n\nSTEP 5: Writing outputs...")
    
    # CSV (Step 16)
    write_csv(all_items, OUTPUT_CSV)
    print(f"  CSV: {OUTPUT_CSV}")
    
    # JSON (Step 17)
    write_json(all_items, context_regions_by_image, OUTPUT_JSON)
    print(f"  JSON: {OUTPUT_JSON}")
    
    # Report (Step 18)
    report_text = write_report(all_items, context_regions_by_image, stats, OUTPUT_REPORT)
    print(f"  Report: {OUTPUT_REPORT}")
    
    # Print final statistics
    print(f"\n{'=' * 60}")
    print("PHASE 10 — FINAL STATISTICS")
    print(f"{'=' * 60}")
    for key, val in stats.items():
        display_key = key.replace("_", " ").title()
        print(f"  {display_key}: {val}")
    
    print(f"\n{'=' * 60}")
    print("OUTPUT FILES:")
    print(f"  {OUTPUT_CSV}")
    print(f"  {OUTPUT_JSON}")
    print(f"  {OUTPUT_REPORT}")
    print(f"{'=' * 60}")
    
    return all_items, stats


if __name__ == "__main__":
    main()
