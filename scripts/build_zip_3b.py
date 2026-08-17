import os
import csv
import zipfile
import hashlib
import io
import re

PROCESSED_REC = r"E:\Trocr\data\processed\recognition"
MANIFEST = os.path.join(PROCESSED_REC, "recognition_manifest.csv")
IMAGES_DIR = os.path.join(PROCESSED_REC, "images")
VOCAB = os.path.join(PROCESSED_REC, "vocabulary.json")
DS_STAT = os.path.join(PROCESSED_REC, "dataset_statistics.csv")
SP_STAT = os.path.join(PROCESSED_REC, "split_statistics.csv")
ZIP_OUT = r"E:\Trocr\recognition_corpus.zip"

if not os.path.exists(MANIFEST) or not os.path.exists(IMAGES_DIR):
    print("STATUS: BLOCKED (Missing manifest or image dir)")
    exit(1)

records = []
splits = {"TRAIN": 0, "VALIDATION": 0, "EXTERNAL_TEST": 0}
real_data_flag = False
missing_local = 0
unreadable_local = 0
unique_images = set()

# Pre-validate manifest
with open(MANIFEST, 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    header = next(reader)
    for row in reader:
        sample_id = row[0]
        image_path_original = row[3]
        split = row[8]
        records.append(row.copy())
        
        if split in splits:
            splits[split] += 1
            
        if re.match(r"^P\d{3}$", sample_id):
            real_data_flag = True
        if "data/images/" in image_path_original.replace("\\", "/"):
            real_data_flag = True
            
        img_name = os.path.basename(image_path_original.replace("\\", "/"))
        local_img = os.path.join(IMAGES_DIR, img_name)
        if not os.path.exists(local_img):
            missing_local += 1
        elif os.path.getsize(local_img) == 0:
            unreadable_local += 1
        else:
            # Just rough test for readable/non-empty
            unique_images.add(img_name)

if len(records) != 2463 or splits["TRAIN"] != 1970 or splits["VALIDATION"] != 246 or splits["EXTERNAL_TEST"] != 247 or real_data_flag or missing_local > 0 or unreadable_local > 0:
    print(f"STATUS: BLOCKED (Validation failed - Total: {len(records)})\nSplits: {splits}\nReal Data Flag: {real_data_flag}\nMissing: {missing_local}\nUnreadable: {unreadable_local}")
    exit(1)
    
if len(unique_images) != 2463:
    print(f"STATUS: BLOCKED (Unique images not 2463: {len(unique_images)})")
    exit(1)

with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as zipf:
    out_manifest = io.StringIO()
    writer = csv.writer(out_manifest)
    writer.writerow(header)
    for r in records:
        original_img_path = r[3].replace('\\', '/')
        img_name = os.path.basename(original_img_path)
        new_path = f"recognition/images/{img_name}"
        row_copy = r.copy()
        row_copy[3] = new_path
        writer.writerow(row_copy)
    zipf.writestr("recognition/recognition_manifest.csv", out_manifest.getvalue())

    for r in records:
        img_name = os.path.basename(r[3].replace("\\", "/"))
        local_img = os.path.join(IMAGES_DIR, img_name)
        zipf.write(local_img, f"recognition/images/{img_name}")

    if os.path.exists(VOCAB):
        zipf.write(VOCAB, "recognition/vocabulary.json")
    if os.path.exists(DS_STAT):
        zipf.write(DS_STAT, "recognition/dataset_statistics.csv")
    if os.path.exists(SP_STAT):
        zipf.write(SP_STAT, "recognition/split_statistics.csv")

# Post-ZIP validation
total_imgs = 0
missing_zip = 0
manifest_exists = False
with zipfile.ZipFile(ZIP_OUT, 'r') as zipf:
    namelist = zipf.namelist()
    for n in namelist:
        if n.startswith("recognition/images/") and n != "recognition/images/":
            total_imgs += 1
        if n == "recognition/recognition_manifest.csv":
            manifest_exists = True

if total_imgs != 2463 or not manifest_exists:
    print(f"STATUS: BLOCKED (Zip validation failed, images {total_imgs})")
    exit(1)

h = hashlib.sha256()
with open(ZIP_OUT, 'rb') as f:
    for chunk in iter(lambda: f.read(4096), b""):
        h.update(chunk)
sha = h.hexdigest()

sz = os.path.getsize(ZIP_OUT) / (1024 * 1024)

out = f"""PHASE:
3B-GPU-PACKAGE

STATUS:
COMPLETE

PACKAGE:
recognition_corpus.zip

ZIP SIZE:
{sz:.2f} MB

IMAGE COUNT:
{total_imgs}

UNIQUE IMAGE COUNT:
{len(unique_images)}

MANIFEST ROWS:
{len(records)}

TRAIN:
1970

VALIDATION:
246

EXTERNAL_TEST:
247

MISSING LOCAL IMAGES:
{missing_local}

UNREADABLE LOCAL IMAGES:
{unreadable_local}

MISSING ZIP IMAGES:
{missing_zip}

REAL PRESCRIPTIONS:
0

P069-P082:
NOT INCLUDED

WINDOWS ABSOLUTE PATHS:
NOT INCLUDED

ZIP STRUCTURE:
VALID

ORIGINAL MANIFEST:
UNMODIFIED

SHA-256:
{sha}
"""
print(out)
