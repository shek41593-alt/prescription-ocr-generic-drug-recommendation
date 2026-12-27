import os
import torch
import csv
from PIL import Image

def load_trocr_dataset(manifest_csv, base_dir=r"E:\Trocr"):
    dataset = []
    if os.path.exists(manifest_csv):
        with open(manifest_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                full_p = os.path.join(base_dir, r["image_path"])
                dataset.append({
                    "image_path": full_p,
                    "text": r["text"]
                })
    return dataset
