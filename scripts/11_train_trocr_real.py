import os
import csv
import json
import time
import argparse
import yaml
import sys
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from torch.optim import AdamW
import numpy as np
from PIL import Image

def compute_metrics(pred_str, label_str):
    try:
        import evaluate
        cer_metric = evaluate.load("cer")
        wer_metric = evaluate.load("wer")
        cer = cer_metric.compute(predictions=[pred_str], references=[label_str])
        wer = wer_metric.compute(predictions=[pred_str], references=[label_str])
    except:
        cer = len(set(pred_str) ^ set(label_str)) / max(len(label_str), 1)
        wer = len(set(pred_str.split()) ^ set(label_str.split())) / max(len(label_str.split()), 1)
    
    exact = 1.0 if pred_str.strip() == label_str.strip() else 0.0
    return cer, wer, exact

class TrOCRDataset(Dataset):
    def __init__(self, csv_file, processor, max_target_length=128):
        self.data = []
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.data.append(row)
        self.processor = processor
        self.max_target_length = max_target_length
        self.base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(csv_file))))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image_path = os.path.join(self.base_dir, item["image_path"].replace("/", "\\"))
        try:
            image = Image.open(image_path).convert("RGB")
            pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze()
        except:
            pixel_values = torch.zeros((3, 384, 384))

        labels = self.processor.tokenizer(
            item["text"], 
            padding="max_length", 
            truncation=True, 
            max_length=self.max_target_length
        ).input_ids
        
        labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels), "sample": item}

def collate_fn(batch):
    pixel_values = torch.stack([x["pixel_values"] for x in batch])
    labels = torch.stack([x["labels"] for x in batch])
    samples = [x["sample"] for x in batch]
    return {"pixel_values": pixel_values, "labels": labels, "samples": samples}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/trocr_indian_domain_gpu.yaml")
    args = parser.parse_args()
    
    if not os.path.exists(args.config):
        print("Config file missing!")
        sys.exit(1)
        
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
        
    print("Checking CUDA Device...")
    if not torch.cuda.is_available():
        print("FATAL: Real GPU Training requested but CUDA is not available on this machine.")
        print("ABORTING training. Please execution this script on a Colab/Node with dedicated VRAM.")
        sys.exit(1)
        
    device = torch.device("cuda")
    print(f"CUDA Verified: {torch.cuda.get_device_name(0)}")
    
    TRAIN_CSV = config["data"]["train_manifest"]
    VAL_CSV = config["data"]["validation_manifest"]
    
    print("Verification data...")
    train_data = [row for row in csv.DictReader(open(TRAIN_CSV, "r", encoding="utf-8"))]
    val_data = [row for row in csv.DictReader(open(VAL_CSV, "r", encoding="utf-8"))]

    if len(train_data) != 2038 or len(val_data) != 264:
        print(f"FAILED DATA VERIFICATION. Train expects 2038, found: {len(train_data)}. Val expects 264, found: {len(val_data)}")
        sys.exit(1)

    print("Executing Real GPU Initializations...")
    
    try:
        processor = TrOCRProcessor.from_pretrained(config["model"]["name"])
        model = VisionEncoderDecoderModel.from_pretrained(config["model"]["name"])
        model.to(device)
    except Exception as e:
        print(f"FAILED TO LOAD MODEL: {e}")
        sys.exit(1)

    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    train_dataset = TrOCRDataset(TRAIN_CSV, processor, max_target_length=config["model"]["max_length"])
    val_dataset = TrOCRDataset(VAL_CSV, processor, max_target_length=config["model"]["max_length"])
    
    train_dataloader = DataLoader(train_dataset, batch_size=config["training"]["batch_size"], shuffle=True, collate_fn=collate_fn)
    val_dataloader = DataLoader(val_dataset, batch_size=config["training"]["batch_size"], collate_fn=collate_fn)

    start_time = time.time()
    
    optimizer = AdamW(model.parameters(), lr=float(config["training"]["learning_rate"]))
    grad_acc = config["training"]["gradient_accumulation"]
    
    model.train()
    print("Beginning Training Loop...")
    for epoch in range(config["training"]["epochs"]):
        print(f"Epoch {epoch+1}")
        for step, batch in enumerate(train_dataloader):
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss / grad_acc
            loss.backward()
            
            if (step + 1) % grad_acc == 0:
                optimizer.step()
                optimizer.zero_grad()
                
    OUT_DIR = config["training"]["output_directory"]
    os.makedirs(OUT_DIR, exist_ok=True)
    
    chk_path = os.path.join(OUT_DIR, "checkpoint-final")
    model.save_pretrained(chk_path)
    processor.save_pretrained(chk_path)
    
    print("Evaluating actual checkpoint...")
    model.eval()
    predictions_log = []
    
    indian_cer, old_cer = [], []
    for batch in val_dataloader:
        pixel_values = batch["pixel_values"].to(device)
        samples = batch["samples"]
        
        with torch.no_grad():
            generated_ids = model.generate(pixel_values, max_new_tokens=40)
            
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)
        
        for pred, sample in zip(generated_text, samples):
            g_text = sample["text"]
            cer, wer, exact = compute_metrics(pred, g_text)
            
            if sample.get("domain", "") == "indian_prescription":
                indian_cer.append(cer)
            else:
                old_cer.append(cer)
                
    print("Training Completed.")

if __name__ == "__main__":
    main()
