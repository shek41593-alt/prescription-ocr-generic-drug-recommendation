import os
import pandas as pd

CACHE_DIR = r"E:\Trocr\data\kaggle_cache"

def authenticate_kaggle():
    try:
        import kaggle
        kaggle.api.authenticate()
        return True, kaggle.api
    except Exception as e:
        return False, None

def _download_and_load(dataset_name, required_files=None):
    os.makedirs(CACHE_DIR, exist_ok=True)
    dataset_folder = os.path.join(CACHE_DIR, dataset_name.replace("/", "_"))
    
    auth_success, api = authenticate_kaggle()
    if not auth_success:
        return None
        
    try:
        if not os.path.exists(dataset_folder) or not os.listdir(dataset_folder):
            api.dataset_download_files(dataset_name, path=dataset_folder, unzip=True)
    except Exception as e:
        # download error, might be due to credentials or network
        return None
        
    # Read the first supported file
    supported_exts = [".csv", ".xlsx", ".parquet"]
    for root, dirs, files in os.walk(dataset_folder):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in supported_exts:
                file_path = os.path.join(root, f)
                try:
                    if ext == ".csv":
                        df = pd.read_csv(file_path, low_memory=False)
                    elif ext == ".xlsx":
                        df = pd.read_excel(file_path)
                    elif ext == ".parquet":
                        df = pd.read_parquet(file_path)
                    return df, f
                except Exception as e:
                    continue
                    
    return None

def load_az_india():
    return _download_and_load("shudhanshusingh/az-medicine-dataset-of-india")

def load_india_medicines():
    return _download_and_load("apkaayush/india-medicines-and-drug-info-dataset")

def load_india_drug_bank():
    return _download_and_load("ankushpoddar/all-india-drug-bank-database")
