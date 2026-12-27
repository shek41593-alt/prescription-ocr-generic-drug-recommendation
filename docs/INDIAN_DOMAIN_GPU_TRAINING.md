# Indian Domain GPU Training Package

## Pre-requisites
Upload the following files to your CUDA-enabled Google Colab or remote GPU instance:
1. `data/processed/trocr/combined_train.csv` (Combines verified Base metrics with new Domain metrics). 
2. `data/processed/trocr/combined_validation.csv`
3. Entire `data/indian_domain/clean/` physical image structure.
4. `configs/trocr_indian_domain_gpu.yaml`
5. `requirements_trocr_gpu.txt`
6. `scripts/11_train_trocr_real.py`
7. `scripts/verify_trocr_gpu_environment.py`

## Instructions
Execute the following verification script on startup *before* fine-tuning to guarantee isolated limits:
```bash
pip install -r requirements_trocr_gpu.txt
python scripts/verify_trocr_gpu_environment.py
```
This script will fail aggressively if overlapping elements corrupt the protected index, or if hardware resources are fundamentally incapable of tensor alignment (via `torch.cuda`). 

## Training Execution
Once verification validates `READY_FOR_GPU: True`, initiate the full integration string utilizing the updated runtime flags natively configured inside the training file logic:
```bash
python scripts/11_train_trocr_real.py --config configs/trocr_indian_domain_gpu.yaml
```

The script natively blocks mock results ensuring no evaluation statistics substitute actual ground-truth inference loops against the validation slices.
