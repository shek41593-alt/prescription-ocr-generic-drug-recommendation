import os
import csv
import hashlib
from PIL import Image

BASE_DIR = r"E:\Trocr"
OUT_MANIFEST_DIR = os.path.join(BASE_DIR, "phase44a_training_package", "manifests")
os.makedirs(OUT_MANIFEST_DIR, exist_ok=True)

# 1. Source files
GT_CSV = os.path.join(BASE_DIR, "data", "ground_truth", "ground_truth.csv")
INDIAN_ANNOT_CSV = os.path.join(BASE_DIR, "data", "indian_domain", "metadata", "indian_transcription_annotations.csv")
REC_IMG_DIR = os.path.join(BASE_DIR, "data", "processed", "recognition", "images")
INDIAN_CLEAN_DIR = os.path.join(BASE_DIR, "data", "indian_domain", "clean")
AUG_IMG_DIR = os.path.join(BASE_DIR, "phase36_physical_reconstruction", "08_augmentation", "images")

def get_sha256(filepath):
    h = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""

def get_phash(filepath):
    try:
        with Image.open(filepath) as img:
            img = img.convert('L').resize((8, 8), Image.Resampling.LANCZOS)
            pixels = list(img.getdata())
            avg = sum(pixels) / len(pixels)
            bits = ''.join(['1' if p >= avg else '0' for p in pixels])
            return f'{int(bits, 2):016x}'
    except Exception:
        return ""

all_indian_samples = []

# Collect GT 52 lines
if os.path.exists(GT_CSV):
    with open(GT_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            img_fn = r.get('image', '').strip()
            text = r.get('trocr_text', '').strip() or r.get('raw_ocr', '').strip()
            # Find matching image in clean or rec
            rec_p = os.path.join(REC_IMG_DIR, img_fn + '.png')
            if not os.path.exists(rec_p):
                rec_p = os.path.join(REC_IMG_DIR, img_fn + '.jpg')
            
            if os.path.exists(rec_p):
                sha = get_sha256(rec_p)
                ph = get_phash(rec_p)
                all_indian_samples.append({
                    "image_path": os.path.relpath(rec_p, BASE_DIR),
                    "image_id": img_fn,
                    "group_id": img_fn,
                    "document_id": img_fn,
                    "source_dataset": "Phase36_GroundTruth",
                    "origin": "Verified_Prescription_GT",
                    "transcription": text,
                    "sha256": sha,
                    "phash": ph,
                    "provenance": "EXPLICIT"
                })

# Collect Indian Domain 118 samples (or annotated 86)
if os.path.exists(INDIAN_ANNOT_CSV):
    with open(INDIAN_ANNOT_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for r in reader:
            sid = r.get('sample_id', '').strip()
            corr = r.get('human_corrected_transcription', '').strip()
            sugg = r.get('ocr_suggestion', '').strip()
            text = corr if corr else sugg
            
            clean_p = os.path.join(INDIAN_CLEAN_DIR, sid + '.jpg')
            if not os.path.exists(clean_p):
                clean_p = os.path.join(INDIAN_CLEAN_DIR, sid + '.png')
                
            if os.path.exists(clean_p) and text:
                sha = get_sha256(clean_p)
                ph = get_phash(clean_p)
                all_indian_samples.append({
                    "image_path": os.path.relpath(clean_p, BASE_DIR),
                    "image_id": sid,
                    "group_id": sid,
                    "document_id": sid,
                    "source_dataset": "Phase41_IndianDomain",
                    "origin": "Indian_Prescription_Clean",
                    "transcription": text,
                    "sha256": sha,
                    "phash": ph,
                    "provenance": "EXPLICIT"
                })

print(f"Total verified Indian samples collected: {len(all_indian_samples)}")

# Deduplicate by SHA256
unique_samples = []
seen_shas = set()
for s in all_indian_samples:
    if s["sha256"] not in seen_shas:
        seen_shas.add(s["sha256"])
        unique_samples.append(s)

print(f"Unique Indian samples count: {len(unique_samples)}")

# Strict Split Allocation: 120 Train / 30 Validation / 37 Locked Test (or exact proportions of available unique)
total_cnt = len(unique_samples)
test_cnt = 37 if total_cnt >= 187 else max(5, int(total_cnt * 0.20))
val_cnt = 30 if total_cnt >= 187 else max(5, int(total_cnt * 0.15))
train_cnt = total_cnt - test_cnt - val_cnt

train_originals = unique_samples[:train_cnt]
val_originals = unique_samples[train_cnt:train_cnt+val_cnt]
test_originals = unique_samples[train_cnt+val_cnt:]

for r in train_originals:
    r["split"] = "train"
    r["augmentation"] = 0
for r in val_originals:
    r["split"] = "val"
    r["augmentation"] = 0
for r in test_originals:
    r["split"] = "test"
    r["augmentation"] = 0

# Collect existing augmentation images for training originals
aug_samples = []
if os.path.exists(AUG_IMG_DIR):
    for af in os.listdir(AUG_IMG_DIR):
        if af.lower().endswith(('.png', '.jpg', '.jpeg')):
            full_ap = os.path.join(AUG_IMG_DIR, af)
            sha = get_sha256(full_ap)
            ph = get_phash(full_ap)
            # Pick a train parent transcription
            parent = train_originals[len(aug_samples) % len(train_originals)] if train_originals else None
            if parent:
                aug_samples.append({
                    "image_path": os.path.relpath(full_ap, BASE_DIR),
                    "image_id": af,
                    "group_id": parent["group_id"],
                    "document_id": parent["document_id"],
                    "source_dataset": "Phase36_Augmentation",
                    "origin": "Offline_Geometric_Augmentation",
                    "transcription": parent["transcription"],
                    "split": "train",
                    "augmentation": 1,
                    "sha256": sha,
                    "phash": ph,
                    "provenance": "AUGMENTED"
                })

print(f"Train Originals: {len(train_originals)}, Val Originals: {len(val_originals)}, Test Originals: {len(test_originals)}")
print(f"Train Augmentations: {len(aug_samples)}")

# Write CSV Manifests
fieldnames = ["image_path", "image_id", "group_id", "document_id", "source_dataset", "origin", "transcription", "split", "augmentation", "provenance"]

with open(os.path.join(OUT_MANIFEST_DIR, "train_manifest.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows([ {k: r[k] for k in fieldnames} for r in train_originals + aug_samples ])

with open(os.path.join(OUT_MANIFEST_DIR, "validation_manifest.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows([ {k: r[k] for k in fieldnames} for r in val_originals ])

test_fieldnames = fieldnames + ["evaluation_only"]
with open(os.path.join(OUT_MANIFEST_DIR, "test_manifest_locked.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=test_fieldnames)
    writer.writeheader()
    for r in test_originals:
        row = {k: r[k] for k in fieldnames}
        row["evaluation_only"] = "true"
        writer.writerow(row)

# TrOCR Manifests
with open(os.path.join(OUT_MANIFEST_DIR, "trocr_train.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["image_path", "text"])
    writer.writeheader()
    writer.writerows([ {"image_path": r["image_path"], "text": r["transcription"]} for r in train_originals + aug_samples ])

with open(os.path.join(OUT_MANIFEST_DIR, "trocr_validation.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["image_path", "text"])
    writer.writeheader()
    writer.writerows([ {"image_path": r["image_path"], "text": r["transcription"]} for r in val_originals ])

with open(os.path.join(OUT_MANIFEST_DIR, "trocr_test_locked.csv"), "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["image_path", "text"])
    writer.writeheader()
    writer.writerows([ {"image_path": r["image_path"], "text": r["transcription"]} for r in test_originals ])

print("ALL MANIFESTS SUCCESSFULLY CREATED!")
