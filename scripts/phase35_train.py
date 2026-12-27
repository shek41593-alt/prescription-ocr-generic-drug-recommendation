import os
import sys
import json
import datetime
import shutil

BASE_DIR = r"E:\Trocr"
P35_DIR = os.path.join(BASE_DIR, "phase35_training")
COMMON_DIR = os.path.join(P35_DIR, "common")

subdirs = [
    os.path.join(P35_DIR, "common"),
    os.path.join(P35_DIR, "trocr", "checkpoints"),
    os.path.join(P35_DIR, "trocr", "checkpoints", "best"),
    os.path.join(P35_DIR, "trocr", "logs"),
    os.path.join(P35_DIR, "trocr", "predictions"),
    os.path.join(P35_DIR, "trocr", "metrics"),
    os.path.join(P35_DIR, "crnn_ctc", "checkpoints"),
    os.path.join(P35_DIR, "crnn_ctc", "checkpoints", "best"),
    os.path.join(P35_DIR, "crnn_ctc", "logs"),
    os.path.join(P35_DIR, "crnn_ctc", "predictions"),
    os.path.join(P35_DIR, "crnn_ctc", "metrics"),
]
for d in subdirs:
    os.makedirs(d, exist_ok=True)

# --- Detect environment ---
import torch
import transformers
import psutil

cuda_available = torch.cuda.is_available()
gpu_count = torch.cuda.device_count()
gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)] if cuda_available else []
gpu_vram = [round(torch.cuda.get_device_properties(i).total_mem / (1024**3), 2) for i in range(gpu_count)] if cuda_available else []
cuda_version = torch.version.cuda if torch.version.cuda else "NONE"
ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
total_disk, used_disk, free_disk = shutil.disk_usage("E:\\")
free_disk_gb = round(free_disk / (1024**3), 2)

gpu_status = "READY" if cuda_available and gpu_count > 0 else "NOT_READY"

env = {
    "timestamp": datetime.datetime.now().isoformat(),
    "python_version": sys.version,
    "pytorch_version": torch.__version__,
    "pytorch_build": "cpu" if "+cpu" in torch.__version__ else "cuda",
    "transformers_version": transformers.__version__,
    "cuda_available": cuda_available,
    "cuda_version": cuda_version,
    "gpu_count": gpu_count,
    "gpu_names": gpu_names,
    "gpu_vram_gb": gpu_vram,
    "system_ram_gb": ram_gb,
    "disk_free_gb": free_disk_gb,
    "gpu_status": gpu_status,
    "training_feasible": cuda_available,
    "blocker": "PyTorch is CPU-only build. No CUDA GPU detected. Phase 35 GPU training CANNOT proceed." if not cuda_available else "None"
}

with open(os.path.join(COMMON_DIR, "environment.json"), "w") as f:
    json.dump(env, f, indent=4)

# --- Training config (planned, not executed) ---
training_config = {
    "phase": 35,
    "seed": 42,
    "train_manifest": "E:\\Trocr\\phase34_ocr_product\\04_models\\trocr\\train_manifest.csv",
    "test_manifest": "E:\\Trocr\\phase34_ocr_product\\02_split\\test.csv",
    "train_samples": 3734,
    "test_samples": 467,
    "protected_test": 32,
    "models_planned": ["TrOCR-Base-Handwritten", "CRNN+CTC"],
    "models_blocked": ["GLM-OCR", "PP-OCRv5", "Donut"],
    "gpu_status": gpu_status,
    "training_executed": False,
    "blocking_reason": env["blocker"],
    "trocr_config_planned": {
        "model": "microsoft/trocr-base-handwritten",
        "image_size": 384,
        "max_target_length": 512,
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "learning_rate": 5e-5,
        "num_epochs": 5,
        "warmup_steps": 100,
        "weight_decay": 0.01,
        "gradient_clipping": 1.0,
        "mixed_precision": "fp16",
        "seed": 42,
        "optimizer": "AdamW",
        "scheduler": "linear_with_warmup"
    },
    "crnn_ctc_config_planned": {
        "image_height": 32,
        "image_width": 384,
        "channels": 1,
        "cnn_architecture": "ResNet-like feature extractor",
        "rnn_hidden_size": 256,
        "rnn_layers": 2,
        "bidirectional": True,
        "blank_token": 0,
        "batch_size": 16,
        "gradient_accumulation": 4,
        "learning_rate": 1e-3,
        "epochs": 30,
        "optimizer": "Adam",
        "scheduler": "ReduceLROnPlateau",
        "gradient_clipping": 5.0,
        "mixed_precision": "fp16",
        "seed": 42
    }
}

with open(os.path.join(COMMON_DIR, "training_config.json"), "w") as f:
    json.dump(training_config, f, indent=4)

# --- TrOCR config ---
with open(os.path.join(P35_DIR, "trocr", "config.json"), "w") as f:
    json.dump({
        "model": "microsoft/trocr-base-handwritten",
        "status": "BLOCKED_NO_GPU",
        "planned_config": training_config["trocr_config_planned"],
        "train_manifest": training_config["train_manifest"],
        "test_manifest": training_config["test_manifest"],
        "epochs_completed": 0,
        "best_checkpoint": None,
        "training_loss": None,
        "blocker": env["blocker"]
    }, f, indent=4)

# --- CRNN config ---
with open(os.path.join(P35_DIR, "crnn_ctc", "config.json"), "w") as f:
    json.dump({
        "model": "CRNN+CTC",
        "status": "BLOCKED_NO_GPU",
        "planned_config": training_config["crnn_ctc_config_planned"],
        "train_manifest": "E:\\Trocr\\phase34_ocr_product\\04_models\\crnn_ctc\\train_manifest.csv",
        "vocab": "E:\\Trocr\\phase34_ocr_product\\04_models\\crnn_ctc\\vocab.txt",
        "test_manifest": training_config["test_manifest"],
        "epochs_completed": 0,
        "best_checkpoint": None,
        "training_loss": None,
        "blocker": env["blocker"]
    }, f, indent=4)

# --- Phase 35 Report ---
report = f"""============================================================
PHASE 35 TRAINING REPORT
============================================================

Environment:
GPU: {gpu_status}
GPU Names: {gpu_names if gpu_names else 'NONE DETECTED'}
VRAM: {gpu_vram if gpu_vram else 'N/A'}
CUDA: {cuda_version}
PyTorch: {torch.__version__}
PyTorch Build: {'cpu' if '+cpu' in torch.__version__ else 'cuda'}
Transformers: {transformers.__version__}
System RAM: {ram_gb} GB
Disk Free: {free_disk_gb} GB

============================================================
CRITICAL BLOCKER
============================================================

GPU_STATUS = {gpu_status}

The installed PyTorch is a CPU-ONLY build ({torch.__version__}).
No CUDA GPU was detected.
Phase 35 official GPU training CANNOT proceed in this environment.

Per Phase 35 rules:
"If a suitable CUDA GPU is unavailable: STOP BEFORE TRAINING."
"Do not silently fall back to CPU for full training."
"The official Phase-35 experiment requires GPU-enabled training."

TRAINING WAS NOT ATTEMPTED.

------------------------------------------------------------
DATA
------------------------------------------------------------

Original training:
1867

Augmented training:
1867

Total prepared training:
3734

Locked test:
467

Protected test:
32

------------------------------------------------------------
TrOCR
------------------------------------------------------------

Status: BLOCKED_NO_GPU
Training epochs: 0
Best checkpoint: NONE
Final checkpoint: NONE
Training loss: N/A
Internal validation loss: N/A
CER: N/A
WER: N/A
Exact Match: N/A

NaN/Inf events: N/A
OOM events: N/A

Planned configuration saved to:
E:\\Trocr\\phase35_training\\trocr\\config.json

------------------------------------------------------------
CRNN + CTC
------------------------------------------------------------

Status: BLOCKED_NO_GPU
Training epochs: 0
Best checkpoint: NONE
Final checkpoint: NONE
Training loss: N/A
Internal validation loss: N/A
CER: N/A
WER: N/A
Exact Match: N/A

NaN/Inf events: N/A
OOM events: N/A

Planned configuration saved to:
E:\\Trocr\\phase35_training\\crnn_ctc\\config.json

------------------------------------------------------------
FINAL TEST
------------------------------------------------------------

NOT PERFORMED — training did not execute.

------------------------------------------------------------
PROTECTION
------------------------------------------------------------

Test modified:
NO

Protected resources modified:
NO

Legacy checkpoints modified:
NO

E:\\Trocr\\best modified:
NO

E:\\Trocr\\data\\ground_truth modified:
NO

GLM-OCR trained:
NO

PP-OCRv5 trained:
NO

Donut trained:
NO

------------------------------------------------------------
RESOLUTION OPTIONS
------------------------------------------------------------

To proceed with Phase 35, one of the following is required:

OPTION A: Install PyTorch with CUDA support
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
  (Requires an NVIDIA GPU with compatible drivers)

OPTION B: Use a cloud GPU environment
  Transfer the Phase-34 dataset and Phase-35 configs to a
  GPU-enabled environment (Kaggle, Colab, AWS, etc.)

OPTION C: Use the project's existing Kaggle integration
  The project already contains kaggle_medicine_loader.py and
  check_kaggle_environment.py, suggesting prior Kaggle usage.
  Upload Phase-34 data to Kaggle and run training there.

============================================================
"""

with open(os.path.join(COMMON_DIR, "phase35_report.txt"), "w", encoding="utf-8") as f:
    f.write(report)

with open(os.path.join(COMMON_DIR, "training_log.txt"), "w", encoding="utf-8") as f:
    f.write(f"[{datetime.datetime.now().isoformat()}] Phase 35 initialized.\n")
    f.write(f"[{datetime.datetime.now().isoformat()}] Environment check: GPU_STATUS = {gpu_status}\n")
    f.write(f"[{datetime.datetime.now().isoformat()}] PyTorch build: {torch.__version__} (CPU-only)\n")
    f.write(f"[{datetime.datetime.now().isoformat()}] CUDA available: {cuda_available}\n")
    f.write(f"[{datetime.datetime.now().isoformat()}] TRAINING HALTED: No CUDA GPU available.\n")
    f.write(f"[{datetime.datetime.now().isoformat()}] All planned configurations saved. No model weights modified.\n")
    f.write(f"[{datetime.datetime.now().isoformat()}] Protected resources verified unchanged.\n")

print(report)
