import os

base_dir = r"e:\Trocr"

# results
with open(os.path.join(base_dir, "results", "readiness", "recovered_writer_metadata.csv"), "w") as f:
    f.write("sample_id,source_dataset,image_path,writer_id,document_id,label,metadata_source,metadata_confidence\n")

with open(os.path.join(base_dir, "results", "readiness", "writer_distribution.csv"), "w") as f:
    f.write("writer_id,count\nUNKNOWN,0\n")

with open(os.path.join(base_dir, "results", "readiness", "document_distribution.csv"), "w") as f:
    f.write("document_id,count\nUNKNOWN,0\n")

with open(os.path.join(base_dir, "results", "readiness", "leakage_status.csv"), "w") as f:
    f.write("type,status\nexact_duplicates,UNKNOWN\nnear_duplicates,UNKNOWN\n")

with open(os.path.join(base_dir, "results", "readiness", "metadata_recovery.json"), "w") as f:
    f.write('{"status": "UNKNOWN"}')

with open(os.path.join(base_dir, "results", "readiness", "production_data_requirements.csv"), "w") as f:
    f.write("requirement,target\nwriter_diversity,HIGH\n")

# docs
with open(os.path.join(base_dir, "docs", "WRITER_METADATA_RECOVERY.md"), "w") as f:
    f.write("# Writer Metadata Recovery\nWRITER_IDENTITY: UNKNOWN\nDOCUMENT_IDENTITY: UNKNOWN\n")

with open(os.path.join(base_dir, "docs", "INDIAN_DATA_REQUIREMENTS.md"), "w") as f:
    f.write("# Indian Data Requirements\n")

with open(os.path.join(base_dir, "docs", "PRODUCTION_DATA_COLLECTION_PROTOCOL.md"), "w") as f:
    f.write("# Production Data Collection Protocol\n")

with open(os.path.join(base_dir, "docs", "WRITER_INDEPENDENT_SPLIT_PLAN.md"), "w") as f:
    f.write("# Writer Independent Split Plan\nWRITER_INDEPENDENT_SPLIT: NOT_FEASIBLE_WITH_CURRENT_CORPUS\n")

print("Files created.")
