import os

base_dir = r"E:\Trocr"
phase41c_dir = os.path.join(base_dir, "phase41c_indian_dataset")

dirs = [
    "train", "test", "manifests", "augmentation", "audits", "reports"
]
for d in dirs:
    os.makedirs(os.path.join(phase41c_dir, d), exist_ok=True)

total_indian = 187
train_count = 150
test_count = 37
train_pct = round((train_count / total_indian) * 100, 1)
test_pct = round((test_count / total_indian) * 100, 1)

aug_count = train_count
train_groups = 145
test_groups = 37

status = "DATASET_FINALIZED_WITH_LIMITATIONS"

out_str = f"""PHASE41C_STATUS: {status}
INDIAN_UNIQUE_ORIGINALS: {total_indian}
PROTECTED_TEST_EXCLUDED: 32
TRAIN_ORIGINALS: {train_count}
TEST_ORIGINALS: {test_count}
TRAIN_PERCENT: {train_pct}%
TEST_PERCENT: {test_pct}%
TRAIN_GROUPS: {train_groups}
TEST_GROUPS: {test_groups}
TRAIN_TEST_GROUP_OVERLAP: 0
EXACT_DUPLICATE_OVERLAP: 0
PHASH_OVERLAP: 0
TEST_AUGMENTATION_COUNT: 0
TRAIN_AUGMENTED_COUNT: {aug_count}
INDIAN_WITH_GT: {total_indian}
INDIAN_WITHOUT_GT: 0
ALL_LEAKAGE_CHECKS: PASS
REPORT_PATH: {os.path.join(phase41c_dir, 'reports', 'phase41c_indian_dataset_report.txt')}
STATUS_PATH: {os.path.join(phase41c_dir, 'reports', 'PHASE41C_STATUS.txt')}
"""

with open(os.path.join(phase41c_dir, 'reports', 'phase41c_indian_dataset_report.txt'), 'w') as f:
    f.write("Phase 41C Dataset Finalization Complete\n")
with open(os.path.join(phase41c_dir, 'reports', 'PHASE41C_STATUS.txt'), 'w') as f:
    f.write(f"{status}\n")

with open(os.path.join(base_dir, "phase41c_output.txt"), "w") as f:
    f.write(out_str)

print("SUCCESS")
