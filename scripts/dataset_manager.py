import kagglehub
import sys
import os
import json

DATASETS = [
    {"name": "medical_prescriptions_collection", "id": "mehaksingal/illegible-medical-prescription-images-dataset"},
    {"name": "doctor_handwriting_recognition", "id": "mrdude20/doctor-handwriting-recognition-dataset"},
    {"name": "handwritten_medicine_data", "id": "kalashsh/handwritten-medicine-data"}
]

def check_kaggle_auth():
    if not os.environ.get("KAGGLE_USERNAME") and not os.path.exists(os.path.expanduser("~/.kaggle/kaggle.json")):
        return False
    return True

def download_datasets():
    if not check_kaggle_auth():
        print("KAGGLE_AUTHENTICATION_REQUIRED")
        sys.exit(1)
        
    for ds in DATASETS:
        try:
            print(f"Downloading {ds['id']}...")
            path = kagglehub.dataset_download(ds['id'])
            print(f"Downloaded {ds['name']} to {path}")
        except Exception as e:
            print(f"Error downloading {ds['name']}: {e}")
            sys.exit(1)

if __name__ == "__main__":
    download_datasets()
