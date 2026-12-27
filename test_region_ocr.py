import os
import cv2
import json
import csv
import torch
import numpy as np
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from paddleocr import PaddleOCR
import preprocessing
import re

TEST_IMAGES_DIR = r"E:\Trocr\test_images"
DEBUG_DIR = r"E:\Trocr\debug"
REGIONS_DIR = os.path.join(DEBUG_DIR, "ocr_regions")
VIS_DIR = os.path.join(DEBUG_DIR, "ocr_regions_visualization")
RESULTS_DIR = r"E:\Trocr\results"

os.makedirs(DEBUG_DIR, exist_ok=True)
os.makedirs(REGIONS_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

test_images = [
    "prescription_01.jpg",
    "prescription_02.jpg",
    "prescription_03.jpg",
    "prescription_04.jpg",
    "prescription_05.jpg"
]

def sort_and_merge_boxes(boxes, img_shape):
    if not boxes:
        return []
    boxes.sort(key=lambda b: b[1])
    
    merged = []
    merged.append(list(boxes[0]))
    
    for current in boxes[1:]:
        nx, ny, nw, nh = current
        px, py, pw, ph = merged[-1]
        
        vertical_overlap = max(0, min(py + ph, ny + nh) - max(py, ny))
        cy_prev = py + ph / 2.0
        cy_curr = ny + nh / 2.0
        
        if abs(cy_prev - cy_curr) < min(ph, nh) * 0.8:
            mx = min(px, nx)
            my = min(py, ny)
            mx_end = max(px + pw, nx + nw)
            my_end = max(py + ph, ny + nh)
            merged[-1] = [mx, my, mx_end - mx, my_end - my]
        else:
            merged.append(list(current))
            
    min_area = img_shape[0] * img_shape[1] * 0.0005
    min_h = 10
    filtered = []
    for (x, y, w, h) in merged:
        if w * h > min_area * 0.5 and h >= min_h:
            filtered.append((x, y, w, h))
    return filtered

def filter_and_rank_regions(boxes):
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

def detect_regions(img_path):
    ocr = PaddleOCR(lang='en', use_angle_cls=True, det=True, rec=False, show_log=False)
    img = cv2.imread(img_path)
    result = ocr.ocr(img_path, cls=True)
    
    boxes = []
    if not result:
        return []
        
    res = result[0] if isinstance(result, list) and len(result) > 0 and isinstance(result[0], list) else result
    
    if res:
        for line in res:
            if not line:
                continue
            
            if isinstance(line, list) or isinstance(line, tuple):
                if len(line) >= 1 and isinstance(line[0], list) and len(line[0]) == 4:
                    box = line[0]
                elif len(line) == 4 and isinstance(line[0], list) and len(line[0]) == 2:
                    box = line
                else:
                    continue
            else:
                continue
                
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            x, y = int(min(xs)), int(min(ys))
            w, h = int(max(xs) - min(xs)), int(max(ys) - min(ys))
            
            padx, pady = 5, 5
            x1 = max(0, x - padx)
            y1 = max(0, y - pady)
            x2 = min(img.shape[1], x + w + padx)
            y2 = min(img.shape[0], y + h + pady)
            boxes.append((x1, y1, x2 - x1, y2 - y1))
            
    merged_boxes = sort_and_merge_boxes(boxes, img.shape)
    return merged_boxes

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

def pad_and_crop(pil_img, box, padding=15):
    x, y, w, h = box
    width, height = pil_img.size
    
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)
    
    cropped = pil_img.crop((x1, y1, x2, y2))
    return cropped

def main():
    print("Loading TrOCR model (Best) ONCE...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = r"E:\Trocr\best"
    
    processor = TrOCRProcessor.from_pretrained(model_path)
    model = VisionEncoderDecoderModel.from_pretrained(model_path).to(device)
    model.eval()
    
    model.config.eos_token_id = getattr(model.config, 'eos_token_id', processor.tokenizer.sep_token_id)
    model.config.pad_token_id = getattr(model.config, 'pad_token_id', processor.tokenizer.pad_token_id)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = processor.tokenizer.eos_token_id
    
    all_results = {}
    csv_rows = []
    
    overall_total_detected = 0
    overall_total_selected = 0
    overall_total_processed = 0
    overall_total_non_empty = 0
    overall_total_repetitive = 0
    overall_total_suspicious = 0
    
    print("\n============================================================")
    print("PHASE 8-CORRECTION — REGION TrOCR")
    print("============================================================")
    
    for img_name in test_images:
        img_path = os.path.join(TEST_IMAGES_DIR, img_name)
        if not os.path.exists(img_path):
            continue
            
        print(f"\nIMAGE:\n{img_name}")
        
        pil_img = preprocessing.load_and_preprocess_image(img_path)
        img_cv = cv2.cvtColor(np.array(pil_img.convert('RGB')), cv2.COLOR_RGB2BGR)
        
        temp_img_path = os.path.join(DEBUG_DIR, "temp_" + img_name)
        cv2.imwrite(temp_img_path, img_cv)
        
        boxes = detect_regions(temp_img_path)
        
        if os.path.exists(temp_img_path):
            os.remove(temp_img_path)
            
        scored_regions = filter_and_rank_regions(boxes)
        # Keep original order!
        selected_regions = [r for r in scored_regions if r["selected_for_ocr"]]
        
        total_detected = len(boxes)
        selected_count = len(selected_regions)
        processed_count = selected_count
        
        print(f"\nDetected regions:\n{total_detected}")
        print(f"\nSelected regions:\n{selected_count}")
        print(f"\nProcessed regions:\n{processed_count}")
        
        overall_total_detected += total_detected
        overall_total_selected += selected_count
        overall_total_processed += processed_count
        
        img_results = []
        vis_img = img_cv.copy()
        
        img_dir_name = os.path.splitext(img_name)[0]
        region_crop_dir = os.path.join(REGIONS_DIR, img_dir_name)
        os.makedirs(region_crop_dir, exist_ok=True)
        
        img_non_empty = 0
        img_repetitive = 0
        img_suspicious = 0
        
        for s_region in scored_regions:
            box = s_region["box"]
            x, y, w, h = box
            if s_region["selected_for_ocr"]:
                cv2.rectangle(vis_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            else:
                cv2.rectangle(vis_img, (x, y), (x+w, y+h), (200, 200, 200), 1)
        
        processed_idx = 0
        for s_region in scored_regions:
            # We record details of all regions
            all_region_metadata = {
                "region_id": s_region["original_index"] + 1,
                "bbox": s_region["box"],
                "width": s_region["w"],
                "height": s_region["h"],
                "area": s_region["area"],
                "rank": s_region["rank"],
                "selected_for_ocr": s_region["selected_for_ocr"],
                "reason": s_region["reason"]
            }
                
            if not s_region["selected_for_ocr"]:
                continue
                
            box = s_region["box"]
            x, y, w, h = box
            
            cropped_pil = pad_and_crop(pil_img, box)
            crop_path = os.path.join(region_crop_dir, f"region_{processed_idx+1:03d}.png")
            cropped_pil.save(crop_path)
            
            cv2.putText(vis_img, f"{processed_idx+1}", (max(0, x), max(0, y-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            pixel_values = processor(images=cropped_pil, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                generated_ids = model.generate(
                    pixel_values,
                    max_length=48,
                    early_stopping=True,
                    num_beams=2,
                    no_repeat_ngram_size=4
                )
            raw_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            clean_text, status = clean_ocr_text(raw_text)
            
            if status != "EMPTY":
                img_non_empty += 1
            if status == "REPETITIVE_OUTPUT":
                img_repetitive += 1
            if status == "SUSPICIOUS":
                img_suspicious += 1
                
            res_dict = {
                "region_id": processed_idx + 1,
                "bbox": [x, y, w, h],
                "raw_ocr": raw_text,
                "clean_ocr": clean_text,
                "status": status,
                "metadata": all_region_metadata
            }
            img_results.append(res_dict)
            csv_rows.append({
                "image": img_name,
                "region_id": processed_idx + 1,
                "raw_ocr": raw_text,
                "clean_ocr": clean_text,
                "status": status
            })
            
            processed_idx += 1
            
        print(f"\nNon-empty:\n{img_non_empty}")
        print(f"\nRepetitive:\n{img_repetitive}")
        print(f"\nSuspicious:\n{img_suspicious}")
        
        overall_total_non_empty += img_non_empty
        overall_total_repetitive += img_repetitive
        overall_total_suspicious += img_suspicious
            
        cv2.imwrite(os.path.join(VIS_DIR, f"{img_dir_name}_regions_ocr.png"), vis_img)
        
        for res in img_results:
            print(f"\nREGION {res['region_id']:02d}")
            print(f"BBOX:\n{res['bbox']}")
            print(f"RAW:\n{res['raw_ocr']}")
            print(f"CLEAN:\n{res['clean_ocr']}")
            print(f"STATUS:\n{res['status']}")
            
        all_results[img_name] = {
            "total_regions_detected": total_detected,
            "regions_selected": selected_count,
            "regions_processed": processed_count,
            "non_empty": img_non_empty,
            "repetitive_outputs": img_repetitive,
            "suspicious": img_suspicious,
            "regions": img_results
        }
        
    print(f"\n--------------------------------------------------")
    print(f"FINAL SUMMARY")
    print(f"--------------------------------------------------")
    print(f"\nTotal detected:\n{overall_total_detected}")
    print(f"\nTotal selected:\n{overall_total_selected}")
    print(f"\nTotal processed:\n{overall_total_processed}")
    print(f"\nTotal non-empty:\n{overall_total_non_empty}")
    print(f"\nTotal repetitive:\n{overall_total_repetitive}")
    print(f"\nTotal suspicious:\n{overall_total_suspicious}")
    print(f"\n============================================================")

    with open(os.path.join(RESULTS_DIR, "phase8_region_ocr.json"), "w", encoding='utf-8') as f:
        json.dump(all_results, f, indent=4)
        
    with open(os.path.join(RESULTS_DIR, "phase8_region_ocr.csv"), "w", encoding='utf-8', newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "region_id", "raw_ocr", "clean_ocr", "status"])
        writer.writeheader()
        writer.writerows(csv_rows)
        
if __name__ == "__main__":
    main()
