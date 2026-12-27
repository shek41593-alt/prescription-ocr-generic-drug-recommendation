import os, csv, json, random, math, datetime
import numpy as np
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_config(path):
    with open(path, "r") as f:
        return json.load(f)

def load_manifest(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def resolve_image_path(relative_path, data_root):
    """Resolve manifest path to actual filesystem path."""
    # Strip leading slashes or drive letters
    clean = relative_path.replace("\\", "/")
    return os.path.join(data_root, clean)

def check_gpu():
    if not torch.cuda.is_available():
        print("GPU_STATUS=NOT_READY")
        print("ERROR: CUDA GPU required. Exiting.")
        return False
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {round(torch.cuda.get_device_properties(0).total_mem/(1024**3),2)} GB")
    return True

def compute_cer(pred, gt):
    """Character Error Rate using edit distance."""
    if len(gt) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    d = [[0]*(len(gt)+1) for _ in range(len(pred)+1)]
    for i in range(len(pred)+1): d[i][0] = i
    for j in range(len(gt)+1): d[0][j] = j
    for i in range(1, len(pred)+1):
        for j in range(1, len(gt)+1):
            cost = 0 if pred[i-1] == gt[j-1] else 1
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+cost)
    return d[len(pred)][len(gt)] / len(gt)

def compute_wer(pred, gt):
    """Word Error Rate."""
    gt_words = gt.split()
    pred_words = pred.split()
    if len(gt_words) == 0:
        return 0.0 if len(pred_words) == 0 else 1.0
    d = [[0]*(len(gt_words)+1) for _ in range(len(pred_words)+1)]
    for i in range(len(pred_words)+1): d[i][0] = i
    for j in range(len(gt_words)+1): d[0][j] = j
    for i in range(1, len(pred_words)+1):
        for j in range(1, len(gt_words)+1):
            cost = 0 if pred_words[i-1] == gt_words[j-1] else 1
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+cost)
    return d[len(pred_words)][len(gt_words)] / len(gt_words)
