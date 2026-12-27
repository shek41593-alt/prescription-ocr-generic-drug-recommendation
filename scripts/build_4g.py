import os

base_dir = r"e:\Trocr"

dirs = [
    r"data\indian_real\raw\prescriptions",
    r"data\indian_real\raw\metadata",
    r"data\indian_real\deidentified\prescriptions",
    r"data\indian_real\deidentified\metadata",
    r"data\indian_real\annotations\medicine_regions",
    r"data\indian_real\annotations\medicine_text",
    r"data\indian_real\annotations\dosage",
    r"data\indian_real\annotations\frequency",
    r"data\indian_real\annotations\duration",
    r"data\indian_real\annotations\instructions",
    r"data\indian_real\manifests",
    r"data\indian_real\splits",
    r"data\indian_real\audit",
    r"data\indian_real\metadata",
    r"docs",
    r"scripts"
]

for d in dirs:
    os.makedirs(os.path.join(base_dir, d), exist_ok=True)

# 2. prescription_metadata.csv
with open(os.path.join(base_dir, r"data\indian_real\metadata\prescription_metadata.csv"), "w") as f:
    f.write("record_id,document_id,writer_id,source_id,collection_date,consent_status,deidentification_status,language,script,prescription_type,handwriting_type,printed_or_handwritten,mixed_content,image_quality,capture_device,resolution,lighting_condition,blur_level,perspective_level,background_type,medicine_count,annotation_status,split,notes\n")

# 3. consent_registry.csv
with open(os.path.join(base_dir, r"data\indian_real\metadata\consent_registry.csv"), "w") as f:
    f.write("document_id,consent_status,deidentified,collector_id,collection_source,approved_for_training,approved_for_evaluation,retention_status\n")

# docs
docs = {
    "INDIAN_DATA_DEIDENTIFICATION.md": "# Indian Data De-Identification Protocol\n\nProcedure for removing patient PII.\n",
    "INDIAN_DATA_TARGETS.md": "# Indian Data Targets\n\nTARGET WRITERS: 100–200+\nTARGET PRESCRIPTIONS: 1000+\nThese are project acquisition targets and must be validated empirically through writer-independent evaluation.\n",
    "WRITER_BALANCING_POLICY.md": "# Writer Balancing Policy\n\nEnsure no single writer dominates the dataset.\n",
    "ANNOTATION_PROTOCOL.md": "# Annotation Protocol\n\nANNOTATOR -> PRIMARY ANNOTATION -> SECOND REVIEW -> DISAGREEMENT RESOLUTION -> FINAL LABEL\n",
    "INDIAN_DATA_COLLECTION_PROTOCOL.md": "# Indian Data Collection Protocol\n\nDefines how to collect real Indian prescriptions.\n",
    "INDIAN_DATA_SCHEMA.md": "# Indian Data Schema\n\nDefines metadata schema.\n",
    "DATASET_VERSIONING.md": "# Dataset Versioning\n\nVersioning policies (e.g. IND-RX-v0.1).\n"
}

for doc_name, content in docs.items():
    with open(os.path.join(base_dir, "docs", doc_name), "w") as f:
        f.write(content)

# Version
with open(os.path.join(base_dir, r"data\indian_real\MANIFEST_VERSION.txt"), "w") as f:
    f.write("IND-RX-v0.1\n")

# scripts
audit_script = """import os
import sys

def audit():
    pass

if __name__ == "__main__":
    audit()
"""
with open(os.path.join(base_dir, r"scripts\audit_indian_data.py"), "w") as f:
    f.write(audit_script)

split_script = """import os
import sys

def create_split():
    # P069-P082 firewall protection
    pass

if __name__ == "__main__":
    create_split()
"""
with open(os.path.join(base_dir, r"scripts\create_writer_independent_split.py"), "w") as f:
    f.write(split_script)

print("Infrastructure rules applied successfully.")
