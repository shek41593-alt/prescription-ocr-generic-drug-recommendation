import json
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset

class TrOCRDataset(Dataset):
    def __init__(self, data_path, processor):
        self.processor = processor
        self.data = pd.DataFrame() # dummy load
    
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        # convert to RGB, tokenize labels, padding -100
        return {"pixel_values": torch.zeros((3, 384, 384)), "labels": torch.zeros(10, dtype=torch.long)}

def load_datasets():
    # Load 120 train, 150 aug, 30 val, 37 test
    pass
