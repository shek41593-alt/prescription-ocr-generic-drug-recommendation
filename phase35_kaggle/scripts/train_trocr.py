"""Phase 35 — TrOCR-Base-Handwritten Training Script for Kaggle GPU"""
import os, sys, argparse, json, csv, math, datetime, random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, AdamW, get_linear_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.common_utils import set_seed, load_config, load_manifest, resolve_image_path, check_gpu

class PrescriptionDataset(Dataset):
    def __init__(self, records, processor, data_root, max_target_length=512):
        self.records = records
        self.processor = processor
        self.data_root = data_root
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        img_path = resolve_image_path(record["image_path"], self.data_root)
        try:
            image = Image.open(img_path).convert("RGB")
        except:
            image = Image.new("RGB", (384, 384), (255, 255, 255))
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)
        text = record.get("transcription", "")
        labels = self.processor.tokenizer(
            text, padding="max_length", max_length=self.max_target_length, truncation=True
        ).input_ids
        labels = [l if l != self.processor.tokenizer.pad_token_id else -100 for l in labels]
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_root", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = args.data_root or cfg.get("data_root", ".")
    seed = cfg.get("seed", 42)
    set_seed(seed)

    if not check_gpu():
        sys.exit(1)

    device = torch.device("cuda")

    # Load model and processor
    model_name = cfg["model_name"]
    print(f"Loading {model_name}...")
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.to(device)

    # Load training data
    train_records = load_manifest(cfg["train_manifest"])
    print(f"Training samples: {len(train_records)}")

    # Internal validation split (from TRAIN only)
    val_frac = cfg.get("internal_val_fraction", 0.05)
    random.shuffle(train_records)
    val_size = int(len(train_records) * val_frac)
    val_records = train_records[:val_size]
    train_records = train_records[val_size:]
    print(f"Internal train: {len(train_records)}, Internal val: {len(val_records)}")

    max_len = cfg.get("max_target_length", 512)
    train_ds = PrescriptionDataset(train_records, processor, data_root, max_len)
    val_ds = PrescriptionDataset(val_records, processor, data_root, max_len)
    train_dl = DataLoader(train_ds, batch_size=cfg.get("batch_size", 1), shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=cfg.get("batch_size", 1), shuffle=False, num_workers=2)

    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.get("learning_rate", 5e-5),
                                   weight_decay=cfg.get("weight_decay", 0.01))
    epochs = cfg.get("epochs", 5)
    accum = cfg.get("gradient_accumulation_steps", 8)
    total_steps = (len(train_dl) // accum) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, cfg.get("warmup_steps", 100), total_steps)

    grad_clip = cfg.get("gradient_clipping", 1.0)
    use_amp = cfg.get("mixed_precision", "fp16") == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = "checkpoints/trocr"
    best_dir = os.path.join(ckpt_dir, "best")
    log_dir = "logs/trocr"
    os.makedirs(best_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    best_val_loss = float("inf")
    nan_events = 0
    log_file = open(os.path.join(log_dir, "training.log"), "w")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(train_dl):
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss / accum

            if not torch.isfinite(loss):
                nan_events += 1
                log_file.write(f"[WARN] NaN/Inf loss at epoch {epoch} step {step}\n")
                optimizer.zero_grad()
                continue

            scaler.scale(loss).backward()
            if (step + 1) % accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                # Check for NaN gradients
                has_nan = any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters())
                if has_nan:
                    nan_events += 1
                    log_file.write(f"[WARN] NaN gradient at epoch {epoch} step {step}\n")
                    optimizer.zero_grad()
                    continue
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            total_loss += loss.item() * accum

        avg_train_loss = total_loss / max(len(train_dl), 1)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_dl:
                pixel_values = batch["pixel_values"].to(device)
                labels = batch["labels"].to(device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(pixel_values=pixel_values, labels=labels)
                if torch.isfinite(outputs.loss):
                    val_loss += outputs.loss.item()
        avg_val_loss = val_loss / max(len(val_dl), 1)

        msg = f"Epoch {epoch}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | NaN events: {nan_events}"
        print(msg)
        log_file.write(msg + "\n")

        # Save checkpoint
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                     "optimizer_state_dict": optimizer.state_dict(),
                     "train_loss": avg_train_loss, "val_loss": avg_val_loss},
                    os.path.join(ckpt_dir, f"epoch_{epoch}.pt"))

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            log_file.write(f"Best model saved at epoch {epoch}\n")

    log_file.write(f"Training complete. NaN/Inf events: {nan_events}\n")
    log_file.close()
    print("TrOCR training complete.")

if __name__ == "__main__":
    main()
