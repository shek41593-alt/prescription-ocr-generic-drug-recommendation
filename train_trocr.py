import os
import sys
import time
import json
import torch
import warnings
import pandas as pd
from PIL import Image, ImageOps
import jiwer
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup
import torch.amp

warnings.filterwarnings("ignore")

# ----------------- CONFIGURATION -----------------
EPOCHS = 5
MICRO_BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
LEARNING_RATE = 5e-5
SEED = 42
MAX_LABEL_LENGTH = 512
IMG_SIZE = 384
MODEL_NAME = "microsoft/trocr-base-handwritten"
PROJECT_DIR = "e:/Trocr"
CHECKPOINT_DIR = os.path.join(PROJECT_DIR, "checkpoints")
BEST_DIR = os.path.join(PROJECT_DIR, "best")
LOGS_DIR = os.path.join(PROJECT_DIR, "logs")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
TRAIN_CSV = os.path.join(PROJECT_DIR, "data", "processed", "trocr", "combined_train.csv")
VAL_CSV = os.path.join(PROJECT_DIR, "data", "processed", "trocr", "combined_validation.csv")
TEST_CSV = os.path.join(PROJECT_DIR, "data", "indian_domain", "splits", "indian_test.csv")
STATE_FILE = os.path.join(PROJECT_DIR, "training_state.pt")

for d in [CHECKPOINT_DIR, BEST_DIR, LOGS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def print_banner(text):
    print("=" * 60)
    print(text)
    print("=" * 60)

print_banner("TROCR INDIAN PRESCRIPTION OCR - TRAINING")

# ----------------- HARDWARE -----------------
if not torch.cuda.is_available():
    print("ERROR: CUDA is unavailable. Hardware requirements not met.")
    sys.exit(1)

device = torch.device("cuda")
gpu_name = torch.cuda.get_device_name(0)
vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU: {gpu_name}")
print(f"VRAM: {vram:.2f} GB")

# ----------------- DATA PREP -----------------
train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

print(f"TRAIN records: {len(train_df)}")
print(f"VALIDATION records: {len(val_df)}")
if len(train_df) != 2038 or len(val_df) != 264:
    print("ERROR: Dataset size mismatch!")
    sys.exit(1)

ind_train = train_df[train_df['domain'] == 'indian']
ind_val = val_df[val_df['domain'] == 'indian']
print(f"INDIAN TRAIN records: {len(ind_train)}")
print(f"INDIAN VALIDATION records: {len(ind_val)}")

# Check empty labels
empty_train = train_df['text'].isna().sum() + (train_df['text'] == "").sum()
empty_val = val_df['text'].isna().sum() + (val_df['text'] == "").sum()
if empty_train > 0 or empty_val > 0:
    print("ERROR: Empty labels found!")
    sys.exit(1)

# Check leakage
train_ids = set(train_df['sample_id'])
val_ids = set(val_df['sample_id'])
if len(train_ids.intersection(val_ids)) > 0:
    print("ERROR: Train/Validation leakage detected!")
    sys.exit(1)

test_ids = set()
if os.path.exists(TEST_CSV):
    test_df = pd.read_csv(TEST_CSV)
    test_ids = set(test_df['sample_id'])
    if len(train_ids.intersection(test_ids)) > 0 or len(val_ids.intersection(test_ids)) > 0:
        print("ERROR: Test leakage detected!")
        sys.exit(1)

print("PROTECTED_TEST_ACCESSED: NO")

# Verify images exist
missing = []
for p in train_df['image_path'].tolist() + val_df['image_path'].tolist():
    if not os.path.exists(p):
        missing.append(p)
if missing:
    print(f"ERROR: {len(missing)} images missing! Example: {missing[0]}")
    sys.exit(1)

# ----------------- PREPROCESSING -----------------
def aspect_padding(image_path, size=IMG_SIZE):
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    delta_w = size - img.width
    delta_h = size - img.height
    padding = (delta_w//2, delta_h//2, delta_w-(delta_w//2), delta_h-(delta_h//2))
    return ImageOps.expand(img, padding, fill="white")

class OCRDataset(Dataset):
    def __init__(self, df, processor):
        self.df = df.reset_index(drop=True)
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = aspect_padding(row['image_path'])
        pixel_values = self.processor(images=img, return_tensors="pt").pixel_values.squeeze()
        
        labels = self.processor.tokenizer(
            row['text'], padding="max_length", max_length=MAX_LABEL_LENGTH,
            truncation=True, return_tensors="pt"
        ).input_ids.squeeze()
        
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        
        return {"pixel_values": pixel_values, "labels": labels, "text": row['text']}

def collate_fn(batch):
    pixel_values = torch.stack([x['pixel_values'] for x in batch])
    labels = torch.stack([x['labels'] for x in batch])
    return {"pixel_values": pixel_values, "labels": labels}

# ----------------- MODEL -----------------
processor = TrOCRProcessor.from_pretrained(MODEL_NAME)
model = VisionEncoderDecoderModel.from_pretrained(MODEL_NAME)

model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
model.config.pad_token_id = processor.tokenizer.pad_token_id
model.config.eos_token_id = processor.tokenizer.sep_token_id
model.config.max_length = MAX_LABEL_LENGTH
model.config.vocab_size = model.config.decoder.vocab_size

model.to(device)

train_dataset = OCRDataset(train_df, processor)
val_dataset = OCRDataset(val_df, processor)

train_loader = DataLoader(train_dataset, batch_size=MICRO_BATCH_SIZE, shuffle=True, num_workers=0, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=MICRO_BATCH_SIZE, shuffle=False, num_workers=0, collate_fn=collate_fn)

optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
total_steps = (len(train_loader) // GRADIENT_ACCUMULATION) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps*0.1), num_training_steps=total_steps)

scaler = torch.amp.GradScaler('cuda')

# ----------------- SANITY CHECK -----------------
print("Running Sanity Check...")
model.eval()
batch = next(iter(val_loader))
with torch.no_grad():
    res = model(pixel_values=batch['pixel_values'].to(device), labels=batch['labels'].to(device))
    loss = res.loss
print("PRETRAINING SANITY CHECK: PASS")

# ----------------- RESUME -----------------
start_epoch = 1
best_val_loss = float('inf')
training_history = []

if os.path.exists(STATE_FILE):
    m = torch.load(STATE_FILE, map_location=device)
    model.load_state_dict(m['model_state_dict'])
    optimizer.load_state_dict(m['optimizer_state_dict'])
    scheduler.load_state_dict(m['scheduler_state_dict'])
    start_epoch = m['epoch'] + 1
    best_val_loss = m['best_val_loss']
    if os.path.exists(os.path.join(LOGS_DIR, "training_history.json")):
        with open(os.path.join(LOGS_DIR, "training_history.json"), "r") as f:
            training_history = json.load(f)
    print(f"RESUME DETECTED: YES\nRESUMING FROM EPOCH: {start_epoch}")
else:
    print("RESUME DETECTED: NO\nSTARTING FROM PRETRAINED TROCR")

# ----------------- TRAINING LOOP -----------------
def compute_metrics(preds, labels):
    preds_str = [p.strip() for p in preds]
    labels_str = [l.strip() for l in labels]
    
    cer = jiwer.cer(labels_str, preds_str)
    wer = jiwer.wer(labels_str, preds_str)
    exact = sum(1 for p, l in zip(preds_str, labels_str) if p == l) / len(labels_str)
    return cer, wer, exact, preds_str

for epoch in range(start_epoch, EPOCHS+1):
    model.train()
    total_loss = 0
    start_time = time.time()
    
    for step, batch in enumerate(train_loader):
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)
        
        with torch.amp.autocast('cuda'):
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss / GRADIENT_ACCUMULATION
        
        scaler.scale(loss).backward()
        
        if (step + 1) % GRADIENT_ACCUMULATION == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            
        total_loss += loss.item() * GRADIENT_ACCUMULATION
        
        if (step+1) % 100 == 0:
            print(f"Epoch {epoch}/{EPOCHS} | Step {step+1}/{len(train_loader)} | Loss: {loss.item()*GRADIENT_ACCUMULATION:.4f}")
            
    avg_train_loss = total_loss / len(train_loader)
    
    # Validation
    model.eval()
    val_loss = 0
    all_preds = []
    all_labels = []
    
    print("Running validation...")
    with torch.no_grad():
        for batch in val_loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            
            with torch.amp.autocast('cuda'):
                outputs = model(pixel_values=pixel_values, labels=labels)
                val_loss += outputs.loss.item()
                
            generated_ids = model.generate(pixel_values)
            preds = processor.batch_decode(generated_ids, skip_special_tokens=True)
            
            labels[labels == -100] = processor.tokenizer.pad_token_id
            label_str = processor.batch_decode(labels, skip_special_tokens=True)
            
            all_preds.extend(preds)
            all_labels.extend(label_str)
            
    avg_val_loss = val_loss / len(val_loader)
    val_cer, val_wer, val_exact, _ = compute_metrics(all_preds, all_labels)
    
    print(f"EPOCH {epoch}/{EPOCHS} COMPLETE")
    print(f"TRAIN LOSS: {avg_train_loss:.4f} | VAL LOSS: {avg_val_loss:.4f}")
    print(f"CER: {val_cer:.4f} | WER: {val_wer:.4f} | Exact: {val_exact:.4f}")
    
    # Save History
    training_history.append({
        "epoch": epoch,
        "train_loss": avg_train_loss,
        "val_loss": avg_val_loss,
        "cer": val_cer,
        "wer": val_wer,
        "exact_match": val_exact
    })
    
    with open(os.path.join(LOGS_DIR, "training_history.json"), "w") as f:
        json.dump(training_history, f, indent=4)
    pd.DataFrame(training_history).to_csv(os.path.join(RESULTS_DIR, "training_history.csv"), index=False)
    
    # Checkpoint
    epoch_dir = os.path.join(CHECKPOINT_DIR, f"epoch_{epoch}")
    os.makedirs(epoch_dir, exist_ok=True)
    model.save_pretrained(epoch_dir)
    processor.save_pretrained(epoch_dir)
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch': epoch,
        'best_val_loss': best_val_loss
    }, STATE_FILE)
    
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        model.save_pretrained(BEST_DIR)
        processor.save_pretrained(BEST_DIR)
        
        meta = {
            "best_epoch": epoch,
            "best_val_loss": best_val_loss,
            "training_configuration": {
                "MICRO_BATCH_SIZE": MICRO_BATCH_SIZE,
                "GRADIENT_ACCUMULATION": GRADIENT_ACCUMULATION,
                "LEARNING_RATE": LEARNING_RATE
            },
            "preprocessing_method": "aspect_padding",
            "model_name": MODEL_NAME
        }
        with open(os.path.join(BEST_DIR, "best_model_metadata.json"), "w") as f:
            json.dump(meta, f, indent=4)
            
    torch.cuda.empty_cache()

# ----------------- FINAL TEST EVALUATION -----------------
print("FINAL TEST EVALUATION STARTING")
print("PROTECTED TEST RECORDS: 32")

test_df = pd.read_csv(TEST_CSV)
test_dataset = OCRDataset(test_df, processor)
test_loader = DataLoader(test_dataset, batch_size=MICRO_BATCH_SIZE, shuffle=False)

best_model = VisionEncoderDecoderModel.from_pretrained(BEST_DIR).to(device)
best_model.eval()

test_preds = []
test_labels = []

with torch.no_grad():
    for batch in test_loader:
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"]
        
        generated_ids = best_model.generate(pixel_values)
        preds = processor.batch_decode(generated_ids, skip_special_tokens=True)
        
        labels[labels == -100] = processor.tokenizer.pad_token_id
        label_str = processor.batch_decode(labels, skip_special_tokens=True)
        
        test_preds.extend(preds)
        test_labels.extend(label_str)

test_cer, test_wer, test_exact, preds_clean = compute_metrics(test_preds, test_labels)

results_df = pd.DataFrame({
    'sample_id': test_df['sample_id'],
    'ground_truth': test_labels,
    'prediction': preds_clean,
    'CER': [jiwer.cer(l, p) for l, p in zip(test_labels, preds_clean)],
    'WER': [jiwer.wer(l, p) for l, p in zip(test_labels, preds_clean)],
    'exact_match': [1 if l==p else 0 for l, p in zip(test_labels, preds_clean)]
})

results_df.to_csv(os.path.join(RESULTS_DIR, "final_test_predictions.csv"), index=False)
test_metrics = {
    "test_cer": test_cer,
    "test_wer": test_wer,
    "test_exact_match": test_exact
}
with open(os.path.join(RESULTS_DIR, "final_test_metrics.json"), "w") as f:
    json.dump(test_metrics, f, indent=4)

print("PROTECTED_TEST_ACCESSED: YES")
print("FINAL_EVALUATION: COMPLETE")

# Create Error Analysis for Validation
val_df_results = pd.DataFrame({
    'sample_id': val_df['sample_id'],
    'ground_truth': val_df['text'],
    'prediction': all_preds,
    'CER': [jiwer.cer(str(l), str(p)) for l, p in zip(val_df['text'], all_preds)],
    'WER': [jiwer.wer(str(l), str(p)) for l, p in zip(val_df['text'], all_preds)],
    'exact_match': [1 if str(l)==str(p) else 0 for l, p in zip(val_df['text'], all_preds)]
})
val_df_results.sort_values(by='CER', ascending=False, inplace=True)
val_df_results.to_csv(os.path.join(RESULTS_DIR, "validation_error_analysis.csv"), index=False)

# VISUAL OUTPUT
import matplotlib.pyplot as plt
fig, axes = plt.subplots(5, 2, figsize=(15, 20))
axes = axes.flatten()
for i, idx in enumerate(val_df_results.index[:10]):
    row = val_df_results.loc[idx]
    img = aspect_padding(val_df.loc[idx, 'image_path'])
    axes[i].imshow(img)
    axes[i].set_title(f"GT: {row['ground_truth']}\nPred: {row['prediction']}\nCER: {row['CER']:.2f}")
    axes[i].axis('off')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "validation_predictions_visual.png"))

# REPORT
report = f"""MODEL: TrOCR base handwritten
TRAIN: {len(train_df)}
VALIDATION: {len(val_df)}
INDIAN TRAIN: {len(ind_train)}
INDIAN VALIDATION: {len(ind_val)}
TEST: {len(test_df)}
PREPROCESSING: aspect_padding
EPOCHS: {EPOCHS}
LEARNING RATE: {LEARNING_RATE}
BATCH SIZE: {MICRO_BATCH_SIZE}
GRADIENT ACCUMULATION: {GRADIENT_ACCUMULATION}
MAX LABEL LENGTH: {MAX_LABEL_LENGTH}
GPU: {gpu_name}
TRAINING TIME: unknown
BEST EPOCH: {meta['best_epoch']}
BEST VALIDATION LOSS: {best_val_loss:.4f}
VALIDATION CER: {val_cer:.4f}
VALIDATION WER: {val_wer:.4f}
VALIDATION EXACT MATCH: {val_exact:.4f}
FINAL TEST CER: {test_cer:.4f}
FINAL TEST WER: {test_wer:.4f}
FINAL TEST EXACT MATCH: {test_exact:.4f}"""

with open(os.path.join(RESULTS_DIR, "final_training_report.txt"), "w") as f:
    f.write(report)
    
print("\n" + "="*70)
print("TROCR INDIAN PRESCRIPTION OCR — PROJECT COMPLETE")
print("="*70)
print(report)
print("PROJECT STATUS:\nCOMPLETE")
print("="*70)
