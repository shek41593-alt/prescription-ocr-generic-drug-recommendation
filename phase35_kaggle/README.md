# Phase 35 — Kaggle GPU Training Package
## Indian Prescription OCR: TrOCR + CRNN/CTC

> **⚠️ WARNING: DO NOT TRAIN OR TUNE ON THE LOCKED 467-RECORD TEST SET.**

## 1. Purpose
Self-contained GPU training package for two OCR models on the Phase-34 prescription dataset.
Canonical project remains at `E:\Trocr`. Kaggle is only the temporary GPU execution environment.

## 2. Dataset Provenance
- **Source**: `E:\Trocr\phase34_ocr_product`
- **Master dataset**: 2,334 verified annotated samples
- **Unique prescription groups**: 2,334
- **Cross-split leakage**: 0

## 3. Train / Test Counts
| Split | Count | Protected |
|-------|-------|-----------|
| TRAIN | 1,867 (+ 1,867 augmented = 3,734) | No |
| TEST  | 467   | 32 protected |

## 4. Test-Lock Policy
The 467 test records are **LOCKED**. They must **NEVER** be used for:
- Training or fine-tuning
- Hyperparameter tuning
- Vocabulary construction
- Augmentation source
- Checkpoint selection

Test evaluation happens **only once**, after training is frozen.

## 5. Kaggle Setup
1. Create a new Kaggle Dataset: upload the `data/` folder contents
2. Create a new Kaggle Notebook with GPU accelerator enabled
3. Mount the dataset

## 6. GPU Requirement
A CUDA-enabled GPU is **required**. The environment check will verify this.

## 7. Dataset Mounting
```
KAGGLE_DATA_ROOT = /kaggle/input/phase35-prescription-ocr
```
All manifests use relative paths prefixed with `data/processed/`.
The training scripts resolve paths using `DATA_ROOT`.

## 8. Environment Check
```bash
python environment_check.py
```

## 9. Package Verification
```bash
python verify_package.py
```

## 10. TrOCR Training
```bash
python scripts/train_trocr.py --config configs/trocr.json
```

## 11. CRNN Training
```bash
python scripts/train_crnn_ctc.py --config configs/crnn_ctc.json
```

## 12. Evaluation (after training is frozen)
```bash
python scripts/evaluate_trocr.py
python scripts/evaluate_crnn_ctc.py
```

## 13. Checkpoint Locations
- TrOCR: `checkpoints/trocr/`
- CRNN: `checkpoints/crnn_ctc/`

## 14. Output Locations
- TrOCR predictions: `outputs/trocr/test_predictions.csv`
- CRNN predictions: `outputs/crnn_ctc/test_predictions.csv`

## 15. Download Results
After training, download from `/kaggle/working/`:
- `checkpoints/` — model weights
- `outputs/` — predictions
- `logs/` — training logs

## 16. Reproducibility
- Seed: **42**
- Deterministic settings enabled where practical

## 17. Safety Rules
1. Never modify the test set
2. Never use test labels during training
3. Never overwrite `E:\Trocr\best`
4. Never fabricate annotations
5. Never use OCR predictions as ground truth
