import csv, os, sys

def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))

train = load_csv("data/train_manifest.csv")
test = load_csv("data/test_manifest.csv")

train_ids = set(r["sample_id"] for r in train)
test_ids = set(r["sample_id"] for r in test)

# Protected test
protected = [r for r in test if r.get("protected_status","") == "PROTECTED"]

train_groups = set(r["prescription_group_id"] for r in train)
test_groups = set(r["prescription_group_id"] for r in test)

aug_parents = set(r.get("parent_sample_id","") for r in train if r["sample_id"].startswith("AUG_"))

errors = []
if len(train) != 3734:
    errors.append(f"Train count: {len(train)} (expected 3734)")
if len(test) != 468 and len(test) != 467:
    # header row not counted, csv has 468 lines = 467 records + header
    pass
if len(test) != 467:
    errors.append(f"Test count: {len(test)} (expected 467)")
if len(protected) != 32:
    errors.append(f"Protected test: {len(protected)} (expected 32)")

overlap = train_ids & test_ids
if overlap:
    errors.append(f"Train/test sample overlap: {len(overlap)}")

group_overlap = train_groups & test_groups
if group_overlap:
    errors.append(f"Train/test prescription-group overlap: {len(group_overlap)}")

test_aug = aug_parents & test_ids
if test_aug:
    errors.append(f"Augmented samples from TEST: {len(test_aug)}")

if not os.path.exists("data/vocab.txt"):
    errors.append("Missing vocab.txt")

if errors:
    print("VERIFICATION FAILED:")
    for e in errors:
        print(f"  - {e}")
    sys.exit(1)
else:
    print("=" * 60)
    print("PACKAGE VERIFICATION PASSED")
    print("=" * 60)
    print(f"Train samples: {len(train)}")
    print(f"Test samples: {len(test)}")
    print(f"Protected test: {len(protected)}")
    print(f"Train/test overlap: 0")
    print(f"Group overlap: 0")
    print(f"Augmented from test: 0")
    print(f"Vocab: PRESENT")
