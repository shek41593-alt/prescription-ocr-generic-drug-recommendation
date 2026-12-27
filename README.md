# TrOCR Indian Prescription OCR

## 1. Project Objective
This project implements an OCR system for handwritten medical prescriptions using TrOCR, with a special focus on Indian domain characteristics.

## 2. Dataset
The project uses a combined dataset of 2,038 training images and 264 validation images. The dataset spans multiple visual domains including specific Indian prescription records (68 train, 18 validation) which are extremely variable in aspect ratios. A protected set of 32 Indian test records is kept entirely isolated until final evaluation.

## 3. CSV Structure
The standard CSV contains: `sample_id`, `image_path`, `text`, `source`, `domain`, `split`. The `text` column is the ground-truth transcription for training and evaluation. 

## 4. Preprocessing
To handle severe aspect ratio variations across prescriptions, we selected `aspect_padding` as the best preprocessing strategy. Images are proportionally resized and padded with white pixels into a `384x384` grid without distortion.

## 5. TrOCR Architecture
This project uses the `microsoft/trocr-base-handwritten` model instantiated through `VisionEncoderDecoderModel` and `TrOCRProcessor`. The model is fine-tuned to map prescription image embeddings directly into tokenized text using a RoBERTa decoder. The max label length is 512, ensuring no long labels are truncated.

## 6. Training Configuration
- **Model:** `microsoft/trocr-base-handwritten`
- **Batch Size:** 1
- **Gradient Accumulation:** 8
- **Learning Rate:** 5e-5
- **Mixed Precision:** FP16
- **Epochs:** 5

## 7. Checkpoint & Resume Mechanism
After every epoch, the script saves full model, processor, and optimizer state backups into `checkpoints/epoch_X/`. If interrupted, training will automatically reload `training_state.pt` and resume from the last completed epoch to ensure robustness.

## 8. Validation Metrics
After each epoch, validation predictions are strictly evaluated on CER, WER, and Exact Match percentages. The model checkpoint yielding the lowest validation loss is automatically archived in `best/`.

## 9. Final Test Evaluation
Only after all tuning is finalized, the isolated `indian_test.csv` (32 instances) is evaluated once. The scores are written to `final_test_metrics.json` and predictions to `final_test_predictions.csv` for objective reporting.

## 10. Inference Usage
```bash
python infer.py --image "path/to/prescription.jpeg"
```
Or for batch:
```bash
python infer_folder.py --folder "path/to/directory"
```

## 11. Demo Usage
```bash
python demo.py
```
An interactive terminal prompt to evaluate arbitrary images against the fine-tuned model.

## 12. Limitations
The model may struggle with highly degraded document lighting and non-Latin character artifacts occasionally present in standard Indian prescriptions. Extreme vertical cropping may cause loss of contextual white-space data.
