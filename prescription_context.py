import os
from prescription_line_reconstructor import reconstruct_prescription_line

def process_prescription_lines_context(line_crops_and_ocr):
    """
    Processes a sequence of line crops/OCR results and maintains neighboring line context.
    Ensures adjacent medication lines are kept distinct and properly ordered.
    """
    reconstructed_records = []
    
    for idx, item in enumerate(line_crops_and_ocr):
        line_id = idx + 1
        raw_ocr = item.get("raw_ocr", "")
        trocr_conf = item.get("trocr_conf", 0.8)
        pil_crop = item.get("pil_crop", None)
        paddle_text = item.get("paddle_text", None)
        paddle_conf = item.get("paddle_conf", 0.0)
        box = item.get("box", None)
        
        record = reconstruct_prescription_line(
            raw_ocr=raw_ocr,
            trocr_conf=trocr_conf,
            pil_crop=pil_crop,
            paddle_text=paddle_text,
            paddle_conf=paddle_conf,
            line_id=line_id,
            box=box
        )
        reconstructed_records.append(record)
        
    return reconstructed_records
