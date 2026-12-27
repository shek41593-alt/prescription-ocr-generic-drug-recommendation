import os
import cv2
import json
import numpy as np
from PIL import Image

try:
    from paddleocr import PaddleOCR
    has_paddle = True
except ImportError:
    has_paddle = False

from region_detector import detect_regions
import preprocessing

DEBUG_DIR = r"E:\Trocr\debug"
REGIONS_DIR = os.path.join(DEBUG_DIR, "regions")
COMPARISON_DIR = os.path.join(DEBUG_DIR, "comparison")

os.makedirs(DEBUG_DIR, exist_ok=True)
os.makedirs(REGIONS_DIR, exist_ok=True)
os.makedirs(COMPARISON_DIR, exist_ok=True)

test_images = [
    "prescription_01.jpg",
    "prescription_02.jpg",
    "prescription_03.jpg",
    "prescription_04.jpg",
    "prescription_05.jpg"
]

TEST_IMAGES_DIR = r"E:\Trocr\test_images"

def sort_and_merge_boxes(boxes, img_shape):
    if not boxes:
        return []
    # boxes format: [(x, y, w, h), ...]
    # Sort top-to-bottom
    boxes.sort(key=lambda b: b[1])
    
    merged = []
    merged.append(list(boxes[0]))
    
    for current in boxes[1:]:
        nx, ny, nw, nh = current
        px, py, pw, ph = merged[-1]
        
        # Check if on same line (y overlap)
        # We consider them on the same line if their vertical centers are close, or significant overlap
        vertical_overlap = max(0, min(py + ph, ny + nh) - max(py, ny))
        vertical_iou = vertical_overlap / min(ph, nh) if min(ph, nh) > 0 else 0
        
        cy_prev = py + ph / 2.0
        cy_curr = ny + nh / 2.0
        
        if abs(cy_prev - cy_curr) < min(ph, nh) * 0.8:
            # same line! Merge them
            mx = min(px, nx)
            my = min(py, ny)
            mx_end = max(px + pw, nx + nw)
            my_end = max(py + ph, ny + nh)
            merged[-1] = [mx, my, mx_end - mx, my_end - my]
        else:
            merged.append(list(current))
            
    # filter out very small noise boxes
    min_area = img_shape[0] * img_shape[1] * 0.0005
    min_h = 10
    filtered = []
    for (x, y, w, h) in merged:
        if w * h > min_area * 0.5 and h >= min_h:
            filtered.append((x, y, w, h))
    return filtered

def detect_paddle(img_path):
    # return list of (x, y, w, h)
    if not has_paddle:
        return []
        
    ocr = PaddleOCR(lang='en', use_angle_cls=True, det=True, rec=False, show_log=False)
    # the image can be loaded with cv2
    img = cv2.imread(img_path)
    result = ocr.ocr(img_path, cls=True)
    print("DEBUG OCR TYPE:", type(result), "LEN:", len(result) if result else 0)
    if result and len(result) > 0:
        print("DEBUG OCR [0] TYPE:", type(result[0]))
        if isinstance(result[0], list) and len(result[0]) > 0:
            print("DEBUG OCR [0][0] TYPE:", type(result[0][0]))
            print("DEBUG OCR [0][0]:", result[0][0])
            
    boxes = []
    if not result:
        return []
    
    res = result[0] if isinstance(result, list) and len(result) > 0 and isinstance(result[0], list) else result
    
    if res:
        for line in res:
            if not line:
                continue
            
            # PaddleOCR returns [[[x1,y1], [x2,y2], [x3,y3], [x4,y4]], ('text', score)] sometimes
            # or just [[[x1,y1], [x2,y2], [x3,y3], [x4,y4]]]
            if isinstance(line, list) or isinstance(line, tuple):
                if len(line) >= 1 and isinstance(line[0], list) and len(line[0]) == 4:
                    box = line[0]
                elif len(line) == 4 and isinstance(line[0], list) and len(line[0]) == 2:
                    box = line
                else:
                    print("Unexpected line format:", line)
                    continue
            else:
                continue
                
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            x, y = int(min(xs)), int(min(ys))
            w, h = int(max(xs) - min(xs)), int(max(ys) - min(ys))
            
            # pad slightly
            padx, pady = 5, 5
            x1 = max(0, x - padx)
            y1 = max(0, y - pady)
            x2 = min(img.shape[1], x + w + padx)
            y2 = min(img.shape[0], y + h + pady)
            boxes.append((x1, y1, x2 - x1, y2 - y1))
            
    merged_boxes = sort_and_merge_boxes(boxes, img.shape)
    return merged_boxes

def save_crops(img, boxes, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    for i, (x, y, w, h) in enumerate(boxes):
        crop = img[y:y+h, x:x+w]
        if crop.size > 0:
            cv2.imwrite(os.path.join(save_dir, f"region_{i+1:03d}.png"), crop)

def draw_boxes(img, boxes, color=(0, 255, 0), thickness=2):
    res_img = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(res_img, (x, y), (x+w, y+h), color, thickness)
    return res_img

def main():
    report = {}
    
    for img_name in test_images:
        img_path = os.path.join(TEST_IMAGES_DIR, img_name)
        if not os.path.exists(img_path):
            print(f"Warning: {img_path} not found.")
            continue
            
        print(f"Processing {img_name}...")
        
        # We need the original image for drawing, but corrected orientation.
        # Use existing preprocessing to load and correct orientation
        pil_img = preprocessing.load_and_preprocess_image(img_path)
        img = cv2.cvtColor(np.array(pil_img.convert('RGB')), cv2.COLOR_RGB2BGR)
        
        # Save a temporary corrected copy for paddleocr to read from
        temp_img_path = os.path.join(DEBUG_DIR, "temp_" + img_name)
        cv2.imwrite(temp_img_path, img)
        
        # 1. OpenCV regions
        # We can just call the modified logic or the original one. 
        # Actually detect_regions takes image_path, we will give it temp_img_path
        opencv_boxes, _, _ = detect_regions(temp_img_path)
        
        # 2. PaddleOCR regions
        paddle_boxes = detect_paddle(temp_img_path)
        
        # Cleanup
        if os.path.exists(temp_img_path):
            os.remove(temp_img_path)
            
        # Stats
        num_opencv = len(opencv_boxes)
        num_paddle = len(paddle_boxes)
        
        report[img_name] = {
            "opencv_regions": num_opencv,
            "paddle_regions": num_paddle,
            "paddle_regions_reasonable": True if num_paddle > 0 else False
        }
        
        # Save crops
        # OpenCV
        opencv_crops_dir = os.path.join(REGIONS_DIR, f"{os.path.splitext(img_name)[0]}_opencv")
        save_crops(img, opencv_boxes, opencv_crops_dir)
        
        # PaddleOCR
        paddle_crops_dir = os.path.join(REGIONS_DIR, os.path.splitext(img_name)[0])
        save_crops(img, paddle_boxes, paddle_crops_dir)
        
        # Draw visualizations
        vis_opencv = draw_boxes(img, opencv_boxes, color=(0, 0, 255))
        vis_paddle = draw_boxes(img, paddle_boxes, color=(0, 255, 0))
        
        # Save individual regions vis
        cv2.imwrite(os.path.join(REGIONS_DIR, f"{os.path.splitext(img_name)[0]}_regions_opencv.png"), vis_opencv)
        cv2.imwrite(os.path.join(REGIONS_DIR, f"{os.path.splitext(img_name)[0]}_regions.png"), vis_paddle)
        
        # Combine side-by-side
        # To handle different sizes safely (though they should be the same as they come from the same img)
        h1, w1 = vis_opencv.shape[:2]
        h2, w2 = vis_paddle.shape[:2]
        mh = max(h1, h2)
        combined = np.zeros((mh, w1 + w2, 3), dtype=np.uint8)
        combined[:h1, :w1] = vis_opencv
        combined[:h2, w1:w1+w2] = vis_paddle
        
        cv2.imwrite(os.path.join(COMPARISON_DIR, f"{os.path.splitext(img_name)[0]}_comparison.png"), combined)
        
        print(f"  OpenCV regions: {num_opencv}")
        print(f"  PaddleOCR regions: {num_paddle}")

    with open(os.path.join(DEBUG_DIR, "region_detection_report.json"), "w") as f:
        json.dump(report, f, indent=4)
        
    print("\n============================================================")
    print("PHASE 7 - TEXT REGION DETECTION")
    print("============================================================")
    for img_name in test_images:
        if img_name in report:
            print(f"{img_name}")
            print(f"OpenCV regions: {report[img_name]['opencv_regions']}")
            print(f"PaddleOCR regions: {report[img_name]['paddle_regions']}\n")
            
    print(f"PaddleOCR detector: {'PASS' if has_paddle else 'FAIL (Not installed)'}")
    print(f"Region visualizations:\n{REGIONS_DIR}")
    print(f"Comparison:\n{COMPARISON_DIR}")
    print("\nNEXT:\nPHASE 8 - REGION -> FINE-TUNED TrOCR")
    print("============================================================")

if __name__ == "__main__":
    main()
