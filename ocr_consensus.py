import os
import re
import difflib
import numpy as np
from PIL import Image

# Global PaddleOCR instance cache to avoid re-initializing per region
_PADDLE_RECOGNIZER = None

def get_paddle_recognizer():
    global _PADDLE_RECOGNIZER
    if _PADDLE_RECOGNIZER is None:
        try:
            from paddleocr import PaddleOCR
            _PADDLE_RECOGNIZER = PaddleOCR(use_angle_cls=False, lang='en', show_log=False)
        except Exception as e:
            print(f"Warning: PaddleOCR recognizer init failed: {e}")
            _PADDLE_RECOGNIZER = False
    return _PADDLE_RECOGNIZER

def normalize_ocr_token_string(text):
    """
    Standardizes whitespace, case, dosage forms, units, routes, and frequencies.
    """
    if not text or not isinstance(text, str):
        return ""
        
    s = text.strip()
    # Replace unicode dashes/crosses
    s = s.replace('\u2013', '-').replace('\u2014', '-').replace('\u00d7', 'x')
    
    # Standardize common dosage form prefixes
    s = re.sub(r'\b(inj|inj\.|injection)\b', 'Inj', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(tab|tab\.|tablet|tablets)\b', 'Tab', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(cap|cap\.|capsule|capsules)\b', 'Cap', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(syp|syp\.|syrup)\b', 'Syp', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(ivf|iv fluid)\b', 'IVF', s, flags=re.IGNORECASE)
    
    # Standardize units
    s = re.sub(r'\b(\d+)\s*(mg|mg\.|mgs)\b', r'\1 mg', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(\d+)\s*(gm|gm\.|g)\b', r'\1 gm', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(\d+)\s*(ml|ml\.|mL)\b', r'\1 ml', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(\d+)\s*ml/hr\b', r'\1 ml/hr', s, flags=re.IGNORECASE)
    
    # Standardize routes
    s = re.sub(r'\b(iv|i\.v\.)\b', 'IV', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(im|i\.m\.)\b', 'IM', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(po|p\.o\.)\b', 'PO', s, flags=re.IGNORECASE)
    
    # Standardize frequencies
    s = re.sub(r'\b(od|o\.d\.)\b', 'OD', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(bd|b\.d\.)\b', 'BD', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(tds|t\.d\.s\.)\b', 'TDS', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(qid|q\.i\.d\.)\b', 'QID', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(sos|s\.o\.s\.)\b', 'SOS', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(hs|h\.s\.)\b', 'HS', s, flags=re.IGNORECASE)
    s = re.sub(r'\b(stat|s\.t\.a\.t\.)\b', 'STAT', s, flags=re.IGNORECASE)
    
    # Standardize numeric frequencies
    s = re.sub(r'\b1\s*[-–\.]\s*0\s*[-–\.]\s*1\b', '1-0-1', s)
    s = re.sub(r'\b1\s*[-–\.]\s*0\s*[-–\.]\s*0\b', '1-0-0', s)
    s = re.sub(r'\b0\s*[-–\.]\s*1\s*[-–\.]\s*0\b', '0-1-0', s)
    s = re.sub(r'\b0\s*[-–\.]\s*0\s*[-–\.]\s*1\b', '0-0-1', s)
    s = re.sub(r'\b1\s*[-–\.]\s*1\s*[-–\.]\s*1\b', '1-1-1', s)
    
    # Clean up double spaces
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def run_paddle_ocr_crop(pil_crop):
    """Runs PaddleOCR recognition on a PIL crop image."""
    paddle_ocr = get_paddle_recognizer()
    if not paddle_ocr:
        return "", 0.0
        
    try:
        np_img = np.array(pil_crop.convert("RGB"))
        res = paddle_ocr.ocr(np_img, cls=False)
        if res and res[0]:
            lines = []
            confs = []
            for item in res[0]:
                if len(item) >= 2 and isinstance(item[1], (tuple, list)):
                    lines.append(item[1][0])
                    confs.append(item[1][1])
            text = " ".join(lines).strip()
            mean_conf = float(np.mean(confs)) if confs else 0.5
            return text, mean_conf
    except Exception as e:
        pass
    return "", 0.0

def build_ocr_consensus(trocr_text, trocr_conf, pil_crop=None, paddle_text=None, paddle_conf=0.0):
    """
    Combines TrOCR and PaddleOCR outputs into a consensus prediction.
    """
    trocr_clean = normalize_ocr_token_string(trocr_text)
    
    if paddle_text is None and pil_crop is not None:
        paddle_text, paddle_conf = run_paddle_ocr_crop(pil_crop)
        
    paddle_clean = normalize_ocr_token_string(paddle_text) if paddle_text else ""
    
    if not trocr_clean and not paddle_clean:
        return {
            "consensus_text": "",
            "consensus_confidence": 0.0,
            "ocr_disagreement": False,
            "trocr_text": trocr_text,
            "trocr_confidence": trocr_conf,
            "paddle_text": paddle_text or "",
            "paddle_confidence": paddle_conf,
            "alternative_ocr_texts": []
        }
        
    if not paddle_clean:
        return {
            "consensus_text": trocr_clean,
            "consensus_confidence": round(trocr_conf, 4),
            "ocr_disagreement": False,
            "trocr_text": trocr_clean,
            "trocr_confidence": trocr_conf,
            "paddle_text": "",
            "paddle_confidence": 0.0,
            "alternative_ocr_texts": [trocr_clean]
        }
        
    if not trocr_clean:
        return {
            "consensus_text": paddle_clean,
            "consensus_confidence": round(paddle_conf, 4),
            "ocr_disagreement": False,
            "trocr_text": "",
            "trocr_confidence": 0.0,
            "paddle_text": paddle_clean,
            "paddle_confidence": paddle_conf,
            "alternative_ocr_texts": [paddle_clean]
        }
        
    # Compare string similarity
    sim = difflib.SequenceMatcher(None, trocr_clean.lower(), paddle_clean.lower()).ratio()
    
    if sim >= 0.85 or trocr_clean.lower() == paddle_clean.lower():
        # High consensus agreement - boost confidence!
        consensus_text = trocr_clean if len(trocr_clean) >= len(paddle_clean) else paddle_clean
        boosted_conf = min(1.0, max(trocr_conf, paddle_conf) * 1.10)
        disagreement = False
    else:
        # Disagreement - keep primary TrOCR or highest confidence OCR
        if trocr_conf >= paddle_conf:
            consensus_text = trocr_clean
            boosted_conf = trocr_conf
        else:
            consensus_text = paddle_clean
            boosted_conf = paddle_conf
        disagreement = True
        
    alternatives = list(set([trocr_clean, paddle_clean]))
    
    return {
        "consensus_text": consensus_text,
        "consensus_confidence": round(boosted_conf, 4),
        "ocr_disagreement": disagreement,
        "similarity_score": round(sim, 4),
        "trocr_text": trocr_clean,
        "trocr_confidence": round(trocr_conf, 4),
        "paddle_text": paddle_clean,
        "paddle_confidence": round(paddle_conf, 4),
        "alternative_ocr_texts": alternatives
    }
