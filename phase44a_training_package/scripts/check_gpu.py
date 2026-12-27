import torch
import sys

def check_gpu():
    print("=== GPU & CUDA ENVIRONMENT CHECK ===")
    cuda_avail = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_avail}")
    print(f"PyTorch Version: {torch.__version__}")
    
    if cuda_avail:
        print(f"GPU Count: {torch.cuda.device_count()}")
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"VRAM Total: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
        print(f"CUDA Runtime: {torch.version.cuda}")
        return True
    else:
        print("TRAINING_STATUS: GPU_BLOCKED (CUDA is not available on local device)")
        return False

if __name__ == "__main__":
    check_gpu()
