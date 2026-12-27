import os
import hashlib

BASE_DIR = r"E:\Trocr"
MANIFEST_DIR = os.path.join(BASE_DIR, "phase44a_training_package", "manifests")
REPORT_HASH_FILE = os.path.join(BASE_DIR, "phase44a_training_package", "reports", "manifest_hashes.txt")

def get_sha256(filepath):
    h = hashlib.sha256()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return ""

def hash_manifests():
    files = [
        "train_manifest.csv",
        "validation_manifest.csv",
        "test_manifest_locked.csv",
        "trocr_train.csv",
        "trocr_validation.csv",
        "trocr_test_locked.csv"
    ]
    
    hashes = []
    for fn in files:
        fp = os.path.join(MANIFEST_DIR, fn)
        if os.path.exists(fp):
            h = get_sha256(fp)
            hashes.append(f"{fn:30s}: {h}")
            
    content = "\n".join(hashes) + "\n"
    with open(REPORT_HASH_FILE, "w", encoding="utf-8") as f:
        f.write(content)
    print("Manifest hashes recorded successfully:\n" + content)

if __name__ == "__main__":
    hash_manifests()
