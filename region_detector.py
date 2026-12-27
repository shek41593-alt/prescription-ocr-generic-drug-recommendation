import cv2
import numpy as np
import os
from PIL import Image

_PADDLE_OCR_CACHE = None

def get_paddle_ocr():
    global _PADDLE_OCR_CACHE
    if _PADDLE_OCR_CACHE is None:
        try:
            from paddleocr import PaddleOCR
            _PADDLE_OCR_CACHE = PaddleOCR(lang='en', use_angle_cls=True, det=True, rec=False, show_log=False)
        except Exception as e:
            print(f"Failed to initialize PaddleOCR: {e}")
            _PADDLE_OCR_CACHE = None
    return _PADDLE_OCR_CACHE

def group_boxes_into_lines(boxes, img_shape):
    """
    Groups bounding boxes into horizontal prescription lines based on spatial coordinates.
    Returns list of dicts: [{"line_box": (x, y, w, h), "word_boxes": [(x, y, w, h), ...]}, ...]
    Sorted strictly top-to-bottom by Y coordinate, with word_boxes sorted left-to-right by X.
    """
    if not boxes:
        return []
    
    # Sort boxes primarily by Y coordinate
    boxes_sorted = sorted(boxes, key=lambda b: (b[1], b[0]))
    
    lines = []
    
    for box in boxes_sorted:
        bx, by, bw, bh = box
        b_cy = by + bh / 2.0
        
        matched_line = None
        for l in lines:
            lx, ly, lw, lh = l["line_box"]
            l_cy = ly + lh / 2.0
            
            vertical_overlap = max(0, min(ly + lh, by + bh) - max(ly, by))
            min_h = min(bh, lh)
            
            if abs(b_cy - l_cy) < min_h * 0.75 or (min_h > 0 and vertical_overlap / min_h > 0.4):
                matched_line = l
                break
                
        if matched_line:
            matched_line["word_boxes"].append(box)
            # Recompute merged line box
            all_x = [w[0] for w in matched_line["word_boxes"]]
            all_y = [w[1] for w in matched_line["word_boxes"]]
            all_x2 = [w[0] + w[2] for w in matched_line["word_boxes"]]
            all_y2 = [w[1] + w[3] for w in matched_line["word_boxes"]]
            
            mx = min(all_x)
            my = min(all_y)
            mw = max(all_x2) - mx
            mh = max(all_y2) - my
            matched_line["line_box"] = (mx, my, mw, mh)
        else:
            lines.append({
                "line_box": (bx, by, bw, bh),
                "word_boxes": [box]
            })
            
    # Sort lines strictly top-to-bottom by Y coordinate of line_box
    lines.sort(key=lambda l: l["line_box"][1])
    
    # Within each line, sort word_boxes strictly left-to-right by X coordinate
    for l in lines:
        l["word_boxes"].sort(key=lambda w: w[0])
        
    return lines

def sort_and_merge_boxes(boxes, img_shape):
    if not boxes:
        return []
    line_groups = group_boxes_into_lines(boxes, img_shape)
    
    min_area = img_shape[0] * img_shape[1] * 0.0003
    min_h = 8
    
    filtered = []
    for lg in line_groups:
        x, y, w, h = lg["line_box"]
        if w * h > min_area * 0.5 and h >= min_h:
            filtered.append((x, y, w, h))
    return filtered

def detect_regions(image_path, debug_dir=None):
    """
    Detect text regions in a prescription image.
    Uses PaddleOCR for text region detection (Phase 7),
    with an OpenCV contour-based fallback if PaddleOCR is not working.
    """
    from preprocessing import load_and_preprocess_image
    img = load_and_preprocess_image(image_path)
    
    cv_image = cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2BGR)
    
    paddle_ocr = get_paddle_ocr()
    paddle_success = False
    regions = []
    
    if paddle_ocr is not None:
        try:
            # Pass cv_image directly to avoid file write
            result = paddle_ocr.ocr(cv_image, cls=True)
            boxes = []
            
            if result:
                res = result[0] if isinstance(result, list) and len(result) > 0 and isinstance(result[0], list) else result
                if res:
                    for line in res:
                        if not line or not (isinstance(line, list) or isinstance(line, tuple)):
                            continue
                        
                        if len(line) >= 1 and isinstance(line[0], list) and len(line[0]) == 4:
                            box = line[0]
                        elif len(line) == 4 and isinstance(line[0], list) and len(line[0]) == 2:
                            box = line
                        else:
                            continue
                            
                        xs = [p[0] for p in box]
                        ys = [p[1] for p in box]
                        x, y = int(min(xs)), int(min(ys))
                        w, h = int(max(xs) - min(xs)), int(max(ys) - min(ys))
                        
                        # Add padding
                        padx, pady = 5, 5
                        x1 = max(0, x - padx)
                        y1 = max(0, y - pady)
                        x2 = min(cv_image.shape[1], x + w + padx)
                        y2 = min(cv_image.shape[0], y + h + pady)
                        boxes.append((x1, y1, x2 - x1, y2 - y1))
            
            regions = sort_and_merge_boxes(boxes, cv_image.shape)
            paddle_success = True
        except Exception as e:
            print(f"PaddleOCR detection failed, falling back to OpenCV. Error: {e}")
            paddle_success = False
            
    if not paddle_success or not regions:
        # OpenCV Fallback
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 10)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 5)) 
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        raw_regions = []
        min_area = cv_image.shape[0] * cv_image.shape[1] * 0.0005
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w * h > min_area and w > h * 1.2:
                # Add padding
                px, py = 15, 15
                x1 = max(0, x - px)
                y1 = max(0, y - py)
                x2 = min(cv_image.shape[1], x + w + px)
                y2 = min(cv_image.shape[0], y + h + py)
                raw_regions.append((x1, y1, x2 - x1, y2 - y1))
                
        # sort top-to-bottom and merge close regions
        regions = sort_and_merge_boxes(raw_regions, cv_image.shape)
        
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        debug_img = cv_image.copy()
        for idx, (x, y, w, h) in enumerate(regions):
            cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(debug_img, f"{idx+1}", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            crop = cv_image[y:y+h, x:x+w]
            if crop.size > 0:
                cv2.imwrite(os.path.join(debug_dir, f"region_{idx+1:03d}.png"), crop)
        cv2.imwrite(os.path.join(debug_dir, "regions_visualization.png"), debug_img)
        
    # Return regions and the PIL image crop list
    pil_crops = []
    for (x, y, w, h) in regions:
        crop_img = img.crop((x, y, x+w, y+h))
        pil_crops.append(crop_img)
        
    return regions, pil_crops, img
