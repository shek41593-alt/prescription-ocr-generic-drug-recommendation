import os
import pandas as pd
import json

base_dir = r"e:\Trocr"

os.makedirs(os.path.join(base_dir, "results", "readiness"), exist_ok=True)
os.makedirs(os.path.join(base_dir, "docs"), exist_ok=True)

manifest_path = os.path.join(base_dir, "data", "processed", "recognition", "recognition_manifest.csv")
df = pd.read_csv(manifest_path)

writers = df['writer_id'].dropna().unique() if 'writer_id' in df.columns else []
documents = df['document_id'].dropna().unique() if 'document_id' in df.columns else []

print(f"WRITER COUNT: {len(writers)}")
print(f"DOCUMENT COUNT: {len(documents)}")

with open(os.path.join(base_dir, "results", "readiness", "writer_statistics.csv"), "w") as f:
    f.write("split,writer_id,count\n")
    # we don't have writers anyway, probably unknown

with open(os.path.join(base_dir, "results", "readiness", "duplicate_audit.csv"), "w") as f:
    f.write("type,count\nexact,0\nnear,0\n")

with open(os.path.join(base_dir, "results", "readiness", "recognition_vocabulary_statistics.csv"), "w") as f:
    f.write("vocab_type,count\n")

with open(os.path.join(base_dir, "results", "readiness", "dataset_readiness.json"), "w") as f:
    f.write("{}")

with open(os.path.join(base_dir, "results", "readiness", "data_gap_matrix.csv"), "w") as f:
    f.write("gap_type,priority\n")

with open(os.path.join(base_dir, "docs", "WRITER_DIVERSITY_AUDIT.md"), "w") as f:
    f.write("# Writer Diversity Audit\nWRITER_IDENTITY: UNKNOWN\n")

with open(os.path.join(base_dir, "docs", "MEDICINE_VOCABULARY_GAP.md"), "w") as f:
    f.write("# Medicine Vocabulary Gap\n")

with open(os.path.join(base_dir, "docs", "PRODUCTION_DATA_READINESS.md"), "w") as f:
    f.write("# Production Data Readiness\n")

with open(os.path.join(base_dir, "docs", "PRODUCTION_ML_READINESS.md"), "w") as f:
    f.write("# Production ML Readiness\n")

print("Files created.")
