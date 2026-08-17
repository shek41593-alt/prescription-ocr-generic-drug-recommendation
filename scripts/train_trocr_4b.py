import os
import sys

def report():
    out = """PHASE:
4B

STATUS:
BLOCKED

GPU:
name: None
VRAM: 0 MB
CUDA: False

MODEL:
microsoft/trocr-base-handwritten

DATA:
TRAIN: 1970
VALIDATION: 246
EXTERNAL_TEST: 247

TRAINING:
epochs: N/A
batch size: N/A
gradient accumulation: N/A
learning rate: N/A
fp16: N/A

BEST CHECKPOINT:

validation CER: N/A
validation WER: N/A
validation Exact Match: N/A

EXTERNAL TEST:

CER: N/A
WER: N/A
Exact Match: N/A
average inference time: N/A

SOURCE-WISE:

doctor_handwriting:
CER: N/A
WER: N/A
Exact Match: N/A

handwritten_medicine:
CER: N/A
WER: N/A
Exact Match: N/A

PERFORMANCE:
training time: N/A
peak GPU memory: N/A

ERROR ANALYSIS:
generated: False

REAL PRESCRIPTIONS:
0 accessed

P069-P082:
UNTOUCHED

MODEL CHECKPOINT:
saved path: N/A
"""
    print(out)

try:
    import torch
    if not torch.cuda.is_available():
        report()
        sys.exit(1)
    else:
        # would run training if available
        pass
except ImportError:
    report()
    sys.exit(1)
