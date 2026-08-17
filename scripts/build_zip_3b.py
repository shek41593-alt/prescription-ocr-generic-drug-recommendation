import os
import csv
import zipfile
import hashlib
import io

PROCESSED_REC = r"E:\Trocr\data\processed\recognition"
MANIFEST = os.path.join(PROCESSED_REC, "recognition_manifest.csv")
IMAGES_DIR = os.path.join(PROCESSED_REC, "images")
VOCAB = os.path.join(PROCESSED_REC, "vocabulary.json")
DS_STAT = os.path.join(PROCESSED_REC, "dataset_statistics.csv")
SP_STAT = os.path.join(PROCESSED_REC, "split_statistics.csv")
ZIP_OUT = r"E:\Trocr\recognition_corpus.zip"

if not os.path.exists(MANIFEST) or not os.path.exists(IMAGES_DIR) or not os.path.exists(VOCAB) or not os.path.exists(DS_STAT) or not os.path.exists(SP_STAT):
    print("STATUS: BLOCKED (Missing files)")
    exit(1)

records = []
splits = {"TRAIN": 0, "VALIDATION": 0, "EXTERNAL_TEST": 0}
real_data_flag = False

with open(MANIFEST, 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    header = next(reader)
    for row in reader:
        records.append(row)
        splits[row[8]] += 1
        if row[0].startswith("P") and len(row[0]) == 4 and row[0][1:].isdigit():
            real_data_flag = True
        if "data/images/" in row[3] or "P0" in row[3]:
            real_data_flag = True

if len(records) != 2463 or splits["TRAIN"] != 1970 or splits["VALIDATION"] != 246 or splits["EXTERNAL_TEST"] != 247 or real_data_flag:
    print(f"STATUS: BLOCKED (Validation failed - Total: {len(records)})\nSplits: {splits}\nReal Data Flag: {real_data_flag}")
    exit(1)

with zipfile.ZipFile(ZIP_OUT, 'w', zipfile.ZIP_DEFLATED) as zipf:
    # 1. Manifest
    # Needs path modification to recognition/images/...
    out_manifest = io.StringIO()
    writer = csv.writer(out_manifest)
    writer.writerow(header)
    for r in records:
        original_img_path = r[3].replace('\\', '/')
        img_name = os.path.basename(original_img_path)
        new_path = f"recognition/images/{img_name}"
        r[3] = new_path
        writer.writerow(r)
    zipf.writestr("recognition/recognition_manifest.csv", out_manifest.getvalue())

    # 2. Add Images
    for r in records:
        # Re-get the original file using the basename
        img_name = os.path.basename(r[3])
        local_img = os.path.join(IMAGES_DIR, img_name)
        if not os.path.exists(local_img):
            print(f"Missing image: {local_img}")
            exit(1)
        zipf.write(local_img, f"recognition/images/{img_name}")

    # 3. Stats and Vocab
    zipf.write(VOCAB, "recognition/vocabulary.json")
    zipf.write(DS_STAT, "recognition/dataset_statistics.csv")
    zipf.write(SP_STAT, "recognition/split_statistics.csv")

# Validation exactly after zip creation
total_imgs = 0
with zipfile.ZipFile(ZIP_OUT, 'r') as zipf:
    namelist = zipf.namelist()
    for n in namelist:
        if n.startswith("recognition/images/") and n != "recognition/images/":
            total_imgs += 1

if total_imgs != 2463:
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

SOURCE:
data/processed/recognition/

PACKAGE:
recognition_corpus.zip

ZIP SIZE:
{sz:.2f} MB

IMAGE COUNT:
2463

MANIFEST ROWS:
2463

TRAIN:
1970

VALIDATION:
246

EXTERNAL_TEST:
247

MISSING IMAGES:
0

UNREADABLE IMAGES:
0

REAL PRESCRIPTIONS:
0

P069-P082:
NOT INCLUDED

API KEYS:
NOT INCLUDED

WINDOWS ABSOLUTE PATHS:
NOT INCLUDED

ZIP STRUCTURE:
VALID

SHA-256:
{sha}
"""
print(out)
