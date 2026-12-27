import re
import numpy as np

# Medical Anchor and Metadata Regex Patterns
DOSAGE_FORM_PATTERN = re.compile(r'\b(?:inj|tab|cap|syp|injection|tablet|capsule|syrup|suspension|drops|cream|ointment|gel|powder)(?:\.|\b)', re.IGNORECASE)
METADATA_PATTERN = re.compile(r'\b(?:\d+(?:\.\d+)?\s*(?:mg|gm|g|mcg|ml|iu|%)|IV|IM|PO|SC|SL|OD|BD|BID|TDS|TID|QID|SOS|STAT|HS|1-0-0|0-1-0|0-0-1|1-0-1|1-1-1|1-1-0|0-1-1|x\s*\d+|\d+\s*days?)\b', re.IGNORECASE)
OTHER_ORDER_PATTERN = re.compile(r'\b(?:IVF|NS|RL|DNS|D5|Normal Saline|Ringer|75\s*ml/hr|100\s*ml/hr|BP|Pulse|SpO2|temp)\b', re.IGNORECASE)

def calculate_spatial_geometry(box):
    """
    Computes geometric properties for a bounding box [x_min, y_min, x_max, y_max] or polygon [[x1,y1],...].
    Returns dict with bounding box metrics.
    """
    if isinstance(box, list) and len(box) == 4 and isinstance(box[0], (int, float)):
        x_min, y_min, x_max, y_max = box
    elif isinstance(box, (list, np.ndarray)) and len(box) >= 4:
        pts = np.array(box).reshape(-1, 2)
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
    else:
        x_min, y_min, x_max, y_max = 0, 0, 100, 20

    width = max(1.0, float(x_max - x_min))
    height = max(1.0, float(y_max - y_min))
    center_x = x_min + width / 2.0
    center_y = y_min + height / 2.0

    return {
        "x_min": float(x_min),
        "y_min": float(y_min),
        "x_max": float(x_max),
        "y_max": float(y_max),
        "width": width,
        "height": height,
        "center_x": center_x,
        "center_y": center_y
    }

def classify_prescription_line(ocr_text):
    """
    Classifies a text line into:
    - MEDICINE_LINE (Contains dosage form or brand/generic name anchor)
    - METADATA_LINE (Contains dosage/route/frequency/duration only)
    - CLINICAL_ORDER (IV fluids, vital signs, procedures)
    - NON_MEDICAL / AMBIGUOUS
    """
    if not ocr_text or not isinstance(ocr_text, str):
        return "AMBIGUOUS"

    text = ocr_text.strip()
    if OTHER_ORDER_PATTERN.search(text):
        return "CLINICAL_ORDER"

    is_dosage_form = bool(DOSAGE_FORM_PATTERN.search(text))
    has_metadata = bool(METADATA_PATTERN.search(text))

    if is_dosage_form:
        return "MEDICINE_LINE"

    # Check if text contains non-metadata words (potential brand name)
    words = [w for w in re.split(r'\s+', text) if w and not METADATA_PATTERN.search(w)]
    if words and len(" ".join(words)) >= 3:
        return "MEDICINE_LINE"
    elif has_metadata:
        return "METADATA_LINE"
    else:
        return "AMBIGUOUS"

def compute_association_score(anchor_geom, meta_geom, anchor_text, meta_text):
    """
    Auditable association scoring model:
    association_score = spatial_proximity + vertical_order + horizontal_alignment + medicine_anchor + metadata_compatibility
    Returns dict containing overall score and component sub-scores.
    """
    # 1. Spatial proximity (Vertical distance relative to anchor height)
    vert_dist = abs(meta_geom["center_y"] - anchor_geom["center_y"])
    max_allowed_dist = max(anchor_geom["height"], meta_geom["height"]) * 2.5
    spatial_proximity_score = max(0.0, 1.0 - (vert_dist / max_allowed_dist))

    # 2. Vertical order (Metadata line should ideally follow or be on the same horizontal plane)
    vertical_order_score = 1.0 if meta_geom["center_y"] >= (anchor_geom["center_y"] - 5.0) else 0.5

    # 3. Horizontal alignment / indentation
    h_diff = abs(meta_geom["x_min"] - anchor_geom["x_min"])
    horizontal_alignment_score = max(0.0, 1.0 - (h_diff / max(100.0, anchor_geom["width"])))

    # 4. Medicine anchor score
    is_anchor = classify_prescription_line(anchor_text) == "MEDICINE_LINE"
    medicine_anchor_score = 1.0 if is_anchor else 0.4

    # 5. Metadata compatibility score
    is_meta = classify_prescription_line(meta_text) in ("METADATA_LINE", "MEDICINE_LINE")
    metadata_compatibility_score = 1.0 if is_meta else 0.3

    final_score = (
        0.35 * spatial_proximity_score +
        0.20 * vertical_order_score +
        0.15 * horizontal_alignment_score +
        0.15 * medicine_anchor_score +
        0.15 * metadata_compatibility_score
    )

    return {
        "spatial_proximity_score": round(spatial_proximity_score, 4),
        "vertical_order_score": round(vertical_order_score, 4),
        "horizontal_alignment_score": round(horizontal_alignment_score, 4),
        "medicine_anchor_score": round(medicine_anchor_score, 4),
        "metadata_compatibility_score": round(metadata_compatibility_score, 4),
        "final_association_score": round(final_score, 4)
    }

def assemble_spatial_prescription_lines(lines_with_boxes):
    """
    Operates on PaddleOCR / TrOCR lines with bounding boxes.
    Sorts top-to-bottom, left-to-right, identifies medicine anchors,
    and associates dangling metadata lines using spatial scoring.
    """
    if not lines_with_boxes:
        return []

    processed_items = []
    for idx, item in enumerate(lines_with_boxes):
        box = item.get("box", [0, idx * 30, 200, idx * 30 + 25])
        ocr_text = item.get("ocr_text", "")
        geom = calculate_spatial_geometry(box)
        line_type = classify_prescription_line(ocr_text)

        processed_items.append({
            "line_id": idx + 1,
            "ocr_text": ocr_text,
            "geometry": geom,
            "line_type": line_type,
            "raw_item": item,
            "associated_metadata": []
        })

    # Sort Top -> Bottom, Left -> Right
    sorted_items = sorted(processed_items, key=lambda x: (x["geometry"]["center_y"], x["geometry"]["center_x"]))

    assembled_records = []
    current_anchor = None

    for item in sorted_items:
        if item["line_type"] in ("MEDICINE_LINE", "CLINICAL_ORDER"):
            if current_anchor:
                assembled_records.append(current_anchor)
            current_anchor = item
        elif item["line_type"] in ("METADATA_LINE", "AMBIGUOUS"):
            if current_anchor:
                score_dict = compute_association_score(
                    current_anchor["geometry"],
                    item["geometry"],
                    current_anchor["ocr_text"],
                    item["ocr_text"]
                )
                if score_dict["final_association_score"] >= 0.50:
                    current_anchor["ocr_text"] += " " + item["ocr_text"]
                    current_anchor["associated_metadata"].append({
                        "text": item["ocr_text"],
                        "score": score_dict
                    })
                else:
                    # Treat as standalone line if association score is low
                    assembled_records.append(item)
            else:
                assembled_records.append(item)

    if current_anchor:
        assembled_records.append(current_anchor)

    return assembled_records
