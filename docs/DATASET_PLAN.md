# Dataset Plan

## External Dataset Usage
Data mapped for experimentation only; original provenance and structural integrity (names, licenses, URLs) will be strictly retained. 
1. **IAM Handwriting Dataset**: General handwriting representation / pretraining.
2. **Doctor's Handwritten Prescription BD Dataset**: Medical handwriting recognition.
3. **Doctor Handwriting Recognition Dataset**: Doctor/writer diversity.
4. **Handwritten Medicine Dataset**: Medicine-name augmentation.
5. **Handwritten Medical Prescription Collection**: Full prescription document contexts.
6. **Roboflow Doctors Prescription Handwriting dataset**: Localization and detection.

*Note: Datasets will not be blindly merged.*

## User's Real Prescriptions (82 Images)
To ensure honest validation, the 82 physical Indian prescriptions will be split:
- **P001 - P014**: Regression / Development benchmark (since they were part of past dev).
- **P015 - P068**: Validation dataset.
- **P069 - P082**: FINAL BLIND TEST SET. 

**STRICT RULE**: P069-P082 remain completely inaccessible to training, fine-tuning, threshold tuning, and model selection. Automatic inspection is banned prior to the frozen pipeline evaluation.
