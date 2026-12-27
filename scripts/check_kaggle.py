import os
import sys

def main():
    try:
        import kagglehub
        path = kagglehub.dataset_download("mehaksingal/illegible-medical-prescription-images-dataset")
        print(f"KAGGLE_PATH: {path}")
        print(f"EXISTS: YES")
    except Exception as e:
        print(f"KAGGLE_PATH: UNKNOWN")
        print(f"EXISTS: NO")
        print(f"ERROR: {e}")

if __name__ == "__main__":
    main()
