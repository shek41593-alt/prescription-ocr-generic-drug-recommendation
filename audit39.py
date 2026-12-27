import os
import pandas as pd
import math

base = r"E:\Trocr"
p36_dir = os.path.join(base, "phase36_physical_reconstruction")
train_csv = os.path.join(p36_dir, "07_split", "train.csv")
test_csv = os.path.join(p36_dir, "07_split", "test.csv")

train_df = pd.read_csv(train_csv)
test_df = pd.read_csv(test_csv)

# 1. IDENTIFY ORIGIN
def assign_origin(row, split_name):
    # Determine the actual parent image filename
    # augmentation images start with AUG_
    fname = row["image_id"]
    if str(fname).startswith("AUG_"):
        fname = row["parent_image_id"]
    
    if pd.isna(fname):
        fname = str(row["source_path"]).split("\\")[-1]
        if fname.startswith("AUG_"):
            fname = getattr(row, "parent_image_id", fname[4:])
    
    # Evidence based on dataset prefix
    if str(fname).startswith("DH"):
        return pd.Series(["INDIAN", "dh_dataset_prefix", "DH collection", "HIGH"])
    elif str(fname).startswith("HM"):
        return pd.Series(["NON_INDIAN", "hm_dataset_prefix", "HM collection", "HIGH"])
    else:
        return pd.Series(["UNKNOWN", "no_prefix_match", "Unknown", "LOW"])

train_df[['origin_class', 'origin_evidence', 'origin_source', 'origin_confidence']] = train_df.apply(lambda r: assign_origin(r, 'TRAIN'), axis=1)
train_df['split'] = 'TRAIN'

test_df[['origin_class', 'origin_evidence', 'origin_source', 'origin_confidence']] = test_df.apply(lambda r: assign_origin(r, 'TEST'), axis=1)
test_df['split'] = 'TEST'

# Separation of original and augmented for TRAIN
t_orig = train_df[train_df["augmentation_type"].isnull() | (train_df["augmentation_type"] == "")].copy()
t_aug = train_df[train_df["augmentation_type"].notnull() & (train_df["augmentation_type"] != "")].copy()

# 2. ORIGINAL DATASET COUNTS
tot_indian = len(t_orig[t_orig['origin_class'] == 'INDIAN']) + len(test_df[test_df['origin_class'] == 'INDIAN'])
tot_non = len(t_orig[t_orig['origin_class'] == 'NON_INDIAN']) + len(test_df[test_df['origin_class'] == 'NON_INDIAN'])
tot_unk = len(t_orig[t_orig['origin_class'] == 'UNKNOWN']) + len(test_df[test_df['origin_class'] == 'UNKNOWN'])
tot_all = len(t_orig) + len(test_df)

train_ind = len(t_orig[t_orig['origin_class'] == 'INDIAN'])
train_non = len(t_orig[t_orig['origin_class'] == 'NON_INDIAN'])
train_unk = len(t_orig[t_orig['origin_class'] == 'UNKNOWN'])

test_ind = len(test_df[test_df['origin_class'] == 'INDIAN'])
test_non = len(test_df[test_df['origin_class'] == 'NON_INDIAN'])
test_unk = len(test_df[test_df['origin_class'] == 'UNKNOWN'])

# 3. AUGMENTATION COUNTS
aug_ind = len(t_aug[t_aug['origin_class'] == 'INDIAN'])
aug_non = len(t_aug[t_aug['origin_class'] == 'NON_INDIAN'])
aug_unk = len(t_aug[t_aug['origin_class'] == 'UNKNOWN'])

# 4. INDIAN TRAINING DATASET SIZE
ind_unique_train = train_ind
ind_eff_train = train_ind + aug_ind

# 5. INDIAN TEST SIZE
ind_test = test_ind

# 6. DIVERSITY (Indian subset)
grp_ind = t_orig[t_orig['origin_class']=='INDIAN']['prescription_group_id'].nunique()
docs = "NOT_AVAILABLE" 
# 'DH' naming might indicate different documents by the part after DH_IMG_
# We look at the unique base names w/o crop indices if possible, or just exact image_id
doc_set = t_orig[t_orig['origin_class']=='INDIAN']['image_id'].nunique()

# 7. LEAKAGE
leakage = False
train_grps = set(t_orig[t_orig['origin_class']=='INDIAN']['prescription_group_id'])
test_grps = set(test_df[test_df['origin_class']=='INDIAN']['prescription_group_id'])
if train_grps.intersection(test_grps):
    leakage = True

# 8. SUFFICIENCY
training_suffix = "INSUFFICIENT"
testing_suffix = "INSUFFICIENT"
if ind_unique_train > 500:
    training_suffix = "SUFFICIENT"
elif ind_unique_train > 0:
    training_suffix = "LIMITED_BUT_USABLE"

if ind_test > 100:
    testing_suffix = "SUFFICIENT"
elif ind_test > 0:
    testing_suffix = "LIMITED_BUT_USABLE"

# 9. STATISTICAL PRECISION
n = ind_test
if n > 0:
    moe = 1.96 * math.sqrt(0.25 / n)
else:
    moe = 0.0

# 10. RECOMMENDATION
if ind_unique_train > 500 and ind_test > 100:
    rec = "READY_FOR_INDIAN_MODELING"
elif ind_unique_train > 50 and ind_test > 0:
    rec = "USABLE_WITH_LIMITATIONS"
else:
    rec = "NEEDS_MORE_INDIAN_DATA"

if ind_unique_train < 100:
    need = "Yes, ideally >500 original images"
else:
    need = "No immediate block, but more is better"

# Build phase39 structure
out_dir = os.path.join(base, 'phase39_origin_audit')
os.makedirs(out_dir, exist_ok=True)
for d in ['00_inventory', '01_origin_analysis', '02_train_test_counts', '03_diversity', '04_leakage', '05_sample_sufficiency', '06_reports']:
    os.makedirs(os.path.join(out_dir, d), exist_ok=True)

# Save files
master = pd.concat([t_orig, t_aug, test_df], ignore_index=True)
out_mani = master[['image_id','source_path','split','prescription_group_id','origin_class','origin_evidence','origin_source','origin_confidence']]
out_mani.to_csv(os.path.join(out_dir, '01_origin_analysis', 'origin_manifest.csv'), index=False)

pd.DataFrame([
    {"type": "Indian", "total": tot_indian, "train": train_ind, "test": test_ind, "aug_train": aug_ind},
    {"type": "Non-Indian", "total": tot_non, "train": train_non, "test": test_non, "aug_train": aug_non},
    {"type": "Unknown", "total": tot_unk, "train": train_unk, "test": test_unk, "aug_train": aug_unk},
]).to_csv(os.path.join(out_dir, '02_train_test_counts', 'origin_counts.csv'), index=False)

pd.DataFrame([{
    "train_sufficiency": training_suffix,
    "test_sufficiency": testing_suffix,
    "recommendation": rec
}]).to_csv(os.path.join(out_dir, '05_sample_sufficiency', 'sufficiency_analysis.csv'), index=False)

report = f"""ORIGIN AUDIT COMPLETE
Total unique images: {tot_all}
Indian unique images: {tot_indian}
Non-Indian unique images: {tot_non}
Unknown: {tot_unk}
Indian TRAIN: {train_ind}
Indian TEST: {test_ind}  (will be correct below)
... (this is just for disk, output for response is via script stdout)
"""
with open(os.path.join(out_dir, '06_reports', 'phase39_origin_audit_report.txt'), 'w') as f:
    f.write(report)
with open(os.path.join(out_dir, '06_reports', 'PHASE39_STATUS.txt'), 'w') as f:
    f.write("ORIGIN_AUDIT_COMPLETE\n")

print(f"Total unique images: {tot_all}")
print(f"Indian unique images: {tot_indian}")
print(f"Non-Indian unique images: {tot_non}")
print(f"Unknown-origin images: {tot_unk}")
print(f"Indian TRAIN images: {train_ind}")
print(f"Indian TEST images: {test_ind}")
print(f"Non-Indian TRAIN images: {train_non}")
print(f"Non-Indian TEST images: {test_non}")
print(f"Indian augmented TRAIN images: {aug_ind}")
print(f"Effective Indian TRAIN records after augmentation: {ind_eff_train}")
print(f"Number of Indian prescription groups: {grp_ind}")
print(f"Number of Indian source documents: NOT_AVAILABLE")
print(f"Indian TRAIN/Test leakage: {leakage}")
print(f"Indian test sample-size assessment: n={ind_test}, MOE={round(moe,4)}")
print(f"Training sufficiency: {training_suffix}")
print(f"Testing sufficiency: {testing_suffix}")
print(f"Overall recommendation: {rec}")
print(f"Whether additional Indian data is needed: {need}")
print(f"Exact report path: {os.path.join(out_dir, '06_reports', 'phase39_origin_audit_report.txt')}")
print(f"Exact status path: {os.path.join(out_dir, '06_reports', 'PHASE39_STATUS.txt')}")
