import os
import hashlib
import json
import csv

BASE_DIR = r"E:\Trocr"
RAW_DIR = os.path.join(BASE_DIR, "data", "indian_domain", "raw")
RESULTS_DIR = os.path.join(BASE_DIR, "results", "indian_domain")
DOCS_DIR = os.path.join(BASE_DIR, "docs")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)

# we will check data/processed or data/raw for other datasets
def get_hashes(path):
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()

def main():
    indian_files = []
    for root, dirs, files in os.walk(RAW_DIR):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                indian_files.append(os.path.join(root, f))
    
    file_info = []
    hash_map = {}
    
    for f in indian_files:
        md5_v, sha256_v = get_hashes(f)
        size = os.path.getsize(f)
        file_info.append({
            'path': f,
            'rel_path': os.path.relpath(f, BASE_DIR).replace('\\', '/'),
            'filename': os.path.basename(f),
            'extension': os.path.splitext(f)[1],
            'size': size,
            'md5': md5_v,
            'sha256': sha256_v
        })
        if md5_v not in hash_map:
            hash_map[md5_v] = []
        hash_map[md5_v].append(f)
        
    unique_images = []
    duplicates = []
    
    dup_group_id = 1
    sample_id_count = 1
    
    for md5_v, paths in dict(sorted(hash_map.items())).items():
        canonical = paths[0]
        c_info = next(info for info in file_info if info['path'] == canonical)
        
        unique_images.append({
            'sample_id': f"IND_{sample_id_count:04d}",
            'original_path': c_info['rel_path'],
            'filename': c_info['filename'],
            'extension': c_info['extension'],
            'file_size': c_info['size'],
            'md5': c_info['md5'],
            'sha256': c_info['sha256']
        })
        sample_id_count += 1
        
        if len(paths) > 1:
            for p in paths[1:]:
                p_info = next(info for info in file_info if info['path'] == p)
                duplicates.append({
                    'duplicate_group_id': dup_group_id,
                    'canonical_file': c_info['rel_path'],
                    'duplicate_file': p_info['rel_path'],
                    'md5': md5_v,
                    'file_size': p_info['size'],
                    'relative_path': p_info['rel_path']
                })
            dup_group_id += 1
            
    # cross dataset check
    existing_hashes = set()
    other_datasets_dirs = [os.path.join(BASE_DIR, "data", "processed"), os.path.join(BASE_DIR, "data", "raw")]
    for d in other_datasets_dirs:
        if not os.path.isdir(d): continue
        for root, dirs, files in os.walk(d):
            if "indian_domain" in root:
                continue
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                    try:
                        md5_v, _ = get_hashes(os.path.join(root, f))
                        existing_hashes.add(md5_v)
                    except:
                        pass
                        
    cross_dataset_exact_matches = 0
    for u in unique_images:
        if u['md5'] in existing_hashes:
            cross_dataset_exact_matches += 1
            
    # Task 5
    expected = 102
    physical = len(indian_files)
    unique = len(unique_images)
    exact_duplicates_count = physical - unique
    extra = unique - expected
    
    with open(os.path.join(RESULTS_DIR, "count_reconciliation.json"), "w") as f:
        json.dump({
            "EXPECTED_NEW_IMAGES": expected,
            "PHYSICAL_FILES": physical,
            "EXACT_DUPLICATE_FILES": exact_duplicates_count,
            "UNIQUE_IMAGES": unique,
            "EXTRA_UNIQUE_IMAGES": extra,
            "CROSS_DATASET_EXACT_MATCHES": cross_dataset_exact_matches
        }, f, indent=4)
        
    with open(os.path.join(RESULTS_DIR, "duplicate_groups.csv"), "w", newline='') as f:
        w = csv.DictWriter(f, fieldnames=['duplicate_group_id', 'canonical_file', 'duplicate_file', 'md5', 'file_size', 'relative_path'])
        w.writeheader()
        w.writerows(duplicates)
        
    with open(os.path.join(RESULTS_DIR, "unique_image_inventory.csv"), "w", newline='') as f:
        w = csv.DictWriter(f, fieldnames=['sample_id', 'original_path', 'filename', 'extension', 'file_size', 'md5', 'sha256'])
        w.writeheader()
        w.writerows(unique_images)
        
    print(f"PHYSICAL: {physical}")
    print(f"DUPS: {exact_duplicates_count}")
    print(f"UNIQUE: {unique}")
    print(f"CROSS: {cross_dataset_exact_matches}")
    print(f"EXTRA: {extra}")
    
if __name__ == "__main__":
    main()
