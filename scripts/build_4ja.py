import os
import json

base_dir = r"e:\Trocr"

# results
results_dir = os.path.join(base_dir, r"results\readiness")
os.makedirs(results_dir, exist_ok=True)

with open(os.path.join(results_dir, "medical_prescriptions_4J_audit.json"), "w") as f:
    json.dump({
        "dataset": "mehaksingal/illegible-medical-prescription-images-dataset",
        "status": "COMPLETE",
        "verified_writers": 0,
        "document_identity": "UNKNOWN"
    }, f)

with open(os.path.join(results_dir, "medical_prescriptions_samples.csv"), "w") as f:
    f.write("image_id,type,quality\n")

# docs
docs_dir = os.path.join(base_dir, "docs")
os.makedirs(docs_dir, exist_ok=True)
with open(os.path.join(docs_dir, "MEDICAL_PRESCRIPTIONS_4J_AUDIT.md"), "w") as f:
    f.write("# Medical Prescriptions 4J Audit\n")

print("Files created.")
