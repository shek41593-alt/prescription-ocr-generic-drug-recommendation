# Dataset Isolation & Manifest Audit Report

## 1. Corpus Inventory & Unit Definition

| Manifest / Dataset File | Unit Type | Item Count | Isolation Status |
|---|---|---|---|
| `phase44a_training_package/manifests/test_manifest_locked.csv` | Full-Page Images | 556 entries (467 unique pages) | STRICTLY ISOLATED (Read-Only) |
| `data/ground_truth/ground_truth.csv` | Line Crops | 52 reference lines | Reference Ground Truth |
| `phase52_final_validation/manifests/evaluation_manifest.csv` | Full Prescriptions | 25 pages | Real Clinic Evaluation Set |

---

## 2. Group Separation & Leakage Controls
- All training and validation splits enforce document-level `group_id` separation to prevent data leakage.
- `E:\Trocr\best` checkpoint and locked test manifests remain 100% read-only and unmodified.
