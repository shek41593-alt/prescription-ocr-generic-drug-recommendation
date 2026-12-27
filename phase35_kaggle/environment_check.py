import sys, os
try:
    import torch
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"GPU {i}: {props.name} | VRAM: {round(props.total_mem/(1024**3),2)} GB")
    else:
        print("GPU_STATUS=NOT_READY")
        print("WARNING: No GPU detected. Training cannot proceed.")
    try:
        import transformers
        print(f"Transformers: {transformers.__version__}")
    except ImportError:
        print("Transformers: NOT_INSTALLED")
    import psutil
    print(f"System RAM: {round(psutil.virtual_memory().total/(1024**3),2)} GB")
    import shutil
    for path in ["/kaggle/working", "."]:
        try:
            t, u, fr = shutil.disk_usage(path)
            print(f"Disk free ({path}): {round(fr/(1024**3),2)} GB")
            break
        except:
            pass
except Exception as e:
    print(f"Environment check failed: {e}")
    sys.exit(1)
