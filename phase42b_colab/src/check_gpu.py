import torch
if not torch.cuda.is_available():
    print("PHASE42B_STATUS: GPU_BLOCKED")
else:
    print("CUDA is available")
