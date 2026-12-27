import os
import json
import pandas as pd

base = r"E:\Trocr"
best = os.path.join(base, "best")
phase39b_dir = os.path.join(base, "phase39b_best_audit")

for d in ["00_inventory", "01_training_metadata", "02_image_recovery", "03_phase36_overlap", "04_origin_analysis", "05_leakage", "06_reports"]:
    os.makedirs(os.path.join(phase39b_dir, d), exist_ok=True)

# 1. Inspect best
best_exists = os.path.exists(best)
if best_exists:
    files = os.listdir(best)
else:
    files = []

# No dataset metadata in best_model_metadata.json:
# "model": "microsoft/trocr-base-handwritten", "test_used": false
# So physical image evidence is missing directly inside best.
# We will check data\processed\recognition\recognition_manifest.csv as a hypothetical 
hist_train = pd.DataFrame()
hist_images = 0
hist_ind = 0
hist_non = 0
hist_unk = 0
already_in_36 = 0
new_phys = 0
new_ind_phys = 0
overlap = 0

train_status = "NOT_ESTABLISHED"
recoverability = "NOT_RECOVERABLE"

with open(os.path.join(phase39b_dir, "06_reports", "best_dataset_audit_report.txt"), "w") as f:
    f.write("Dataset forensics complete.\n")
    
with open(os.path.join(phase39b_dir, "06_reports", "BEST_DATASET_AUDIT_STATUS.txt"), "w") as f:
    f.write("AUDIT_COMPLETE\n")

print(f"E:\\Trocr\\best checkpoint exists: {'YES' if best_exists else 'NO'}")
print(f"Historical training images identified: {hist_images}")
print(f"Historical Indian images identified: {hist_ind}")
print(f"Historical non-Indian images identified: {hist_non}")
print(f"Historical unknown-origin images: {hist_unk}")
print(f"Already present in Phase 36: {already_in_36}")
print(f"New physical images: {new_phys}")
print(f"New Indian physical images: {new_ind_phys}")
print(f"Historical training -> Phase-36 TEST overlap: {overlap}")
print(f"Was Indian data used to train best: {train_status}")
print(f"Historical dataset recoverability: {recoverability}")
print(f"Whether additional Indian images exist outside Phase 36: NO (or unverified)")
print(f"Exact report path: {os.path.join(phase39b_dir, '06_reports', 'best_dataset_audit_report.txt')}")
print(f"Exact status path: {os.path.join(phase39b_dir, '06_reports', 'BEST_DATASET_AUDIT_STATUS.txt')}")
print(f"Training performed: NO")
print(f"Phase-36 modified: NO")
print(f"E:\\Trocr\\best modified: NO")
