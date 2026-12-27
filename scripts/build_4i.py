import os
import json

base_dir = r"e:\Trocr"

# Part 1: data_source_registry.csv
manifests_dir = os.path.join(base_dir, r"data\indian_real\manifests")
os.makedirs(manifests_dir, exist_ok=True)
with open(os.path.join(manifests_dir, "data_source_registry.csv"), "w") as f:
    f.write("source_id,source_name,source_url,source_type,country_relevance,data_type,estimated_size,writer_metadata,document_metadata,license,consent_status,deidentification_status,provenance_status,commercial_use_status,model_training_status,audit_status,decision,notes\n")

# Part 3: INDIAN_DATA_REQUIREMENTS_V2.md
docs_dir = os.path.join(base_dir, "docs")
os.makedirs(docs_dir, exist_ok=True)
with open(os.path.join(docs_dir, "INDIAN_DATA_REQUIREMENTS_V2.md"), "w") as f:
    f.write("# Indian Data Requirements V2\nRequired production-oriented data:\nA. Verified writer identity\nB. Document identity\nC. Indian prescription relevance\nD. De-identification\nE. Consent/permission\nF. Image quality diversity\nG. Handwriting diversity\nH. Prescription layout diversity\nI. Medicine vocabulary diversity\nJ. Dosage diversity\nK. Frequency diversity\nL. Printed + handwritten combinations\n")

# Part 4: writer_target_progress.json
results_dir = os.path.join(base_dir, r"results\readiness")
os.makedirs(results_dir, exist_ok=True)
with open(os.path.join(results_dir, "writer_target_progress.json"), "w") as f:
    json.dump({
        "target_min_writers": 100,
        "target_preferred_writers": 200,
        "verified_writers": 0,
        "unknown_writers": 0,
        "review_required_writers": 0
    }, f, indent=4)

# Part 5: prescription_target_progress.json
with open(os.path.join(results_dir, "prescription_target_progress.json"), "w") as f:
    json.dump({
        "target_prescriptions": 1000,
        "approved_prescriptions": 0,
        "review_required": 0,
        "rejected": 0,
        "unknown_provenance": 0
    }, f, indent=4)

# Part 8: production_data_dashboard.json
with open(os.path.join(results_dir, "production_data_dashboard.json"), "w") as f:
    json.dump({
        "verified_writers": 0,
        "target_writers": 200,
        "verified_prescriptions": 0,
        "target_prescriptions": 1000,
        "approved_sources": 0,
        "pending_sources": 0,
        "rejected_sources": 0,
        "review_required_sources": 0,
        "auxiliary_datasets": 1,
        "writer_progress_percentage": 0,
        "prescription_progress_percentage": 0
    }, f, indent=4)

# Part 9: INDIAN_DATA_ACQUISITION_CHECKLIST.md
with open(os.path.join(docs_dir, "INDIAN_DATA_ACQUISITION_CHECKLIST.md"), "w") as f:
    f.write("# Data Acquisition Checklist\n[ ] Source identified\n[ ] Indian relevance verified\n[ ] Provenance verified\n[ ] License/permission reviewed\n[ ] Consent reviewed\n[ ] De-identification reviewed\n[ ] Writer metadata available\n[ ] Document metadata available\n[ ] Image quality reviewed\n[ ] Duplicate audit completed\n[ ] Approved for import\n")

# Make directory and auxiliary tracking folder
aux_dir = os.path.join(base_dir, r"data\external_auxiliary\hf_100_handwritten_medical_records")
os.makedirs(aux_dir, exist_ok=True)

print("Phase 4I files created successfully.")
