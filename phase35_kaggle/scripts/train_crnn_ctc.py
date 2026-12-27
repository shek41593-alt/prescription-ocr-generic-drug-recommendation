"""Phase 35 — CRNN + CTC Training Script for Kaggle GPU"""
import os, sys, argparse, json, csv, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.common_utils import set_seed, load_config, load_manifest, resolve_image_path, check_gpu

class CRNN(nn.Module):
    def __init__(self, img_h, nc, nclass, nh, n_rnn=2, bidirectional=True):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(nc, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, 2, 1, 0), nn.BatchNorm2d(512), nn.ReLU()
        )
        self.rnn = nn.LSTM(512, nh, n_rnn, bidirectional=bidirectional, batch_first=True)
        d = 2 if bidirectional else 1
        self.linear = nn.Linear(nh * d, nclass)

    def forward(self, x):
        conv = self.cnn(x)  # (B, 512, 1, W)
        b, c, h, w = conv.size()
        conv = conv.squeeze(2).permute(0, 2, 1)  # (B, W, 512)
        rnn_out, _ = self.rnn(conv)
        output = self.linear(rnn_out)  # (B, W, nclass)
        return output.permute(1, 0, 2)  # (T, B, nclass) for CTC

class CRNNDataset(Dataset):
    def __init__(self, records, vocab, data_root, img_h=32, img_w=384):
        self.records = records
        self.vocab = vocab
        self.char2idx = {c: i+1 for i, c in enumerate(vocab)}  # 0 = blank
        self.data_root = data_root
        self.transform = T.Compose([
            T.Resize((img_h, img_w)),
            T.Grayscale(),
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,))
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        img_path = resolve_image_path(rec["image_path"], self.data_root)
        try:
            img = Image.open(img_path).convert("RGB")
        except:
            img = Image.new("RGB", (384, 32), (255, 255, 255))
        img = self.transform(img)
        text = rec.get("transcription", "")
        target = [self.char2idx.get(c, 0) for c in text]
        return img, torch.tensor(target, dtype=torch.long), len(target)

def collate_fn(batch):
    images, targets, lengths = zip(*batch)
    images = torch.stack(images)
    target_lengths = torch.tensor(lengths, dtype=torch.long)
    targets = torch.cat(targets)
    return images, targets, target_lengths

def load_vocab(path):
    chars = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("#") or not line:
                continue
            chars.append(line)
    return chars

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
    vocab = load_vocab(cfg["vocab_path"])
    nclass = len(vocab) + 1  # +1 for CTC blank
    print(f"Vocabulary size: {len(vocab)}, Classes (with blank): {nclass}")

    records = load_manifest(cfg["train_manifest"])
    print(f"Training samples: {len(records)}")

    # Internal val split
    random.shuffle(records)
    val_frac = cfg.get("internal_val_fraction", 0.05)
    val_size = int(len(records) * val_frac)
    val_records = records[:val_size]
    train_records = records[val_size:]

    img_h = cfg.get("image_height", 32)
    img_w = cfg.get("image_width", 384)
    train_ds = CRNNDataset(train_records, vocab, data_root, img_h, img_w)
    val_ds = CRNNDataset(val_records, vocab, data_root, img_h, img_w)
    bs = cfg.get("batch_size", 16)
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate_fn, num_workers=2)
    val_dl = DataLoader(val_ds, batch_size=bs, shuffle=False, collate_fn=collate_fn, num_workers=2)

    nh = cfg.get("rnn_hidden_size", 256)
    n_rnn = cfg.get("rnn_layers", 2)
    bidir = cfg.get("bidirectional", True)
    model = CRNN(img_h, 1, nclass, nh, n_rnn, bidir).to(device)

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.get("learning_rate", 1e-3))
    grad_clip = cfg.get("gradient_clipping", 5.0)
    epochs = cfg.get("epochs", 30)

    ckpt_dir = "checkpoints/crnn_ctc"
    best_dir = os.path.join(ckpt_dir, "best")
    log_dir = "logs/crnn_ctc"
    os.makedirs(best_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    best_val_loss = float("inf")
    nan_events = 0
    log_file = open(os.path.join(log_dir, "training.log"), "w")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for step, (images, targets, target_lengths) in enumerate(train_dl):
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            logits = model(images)  # (T, B, C)
            T_len = logits.size(0)
            B = logits.size(1)
            input_lengths = torch.full((B,), T_len, dtype=torch.long, device=device)
            log_probs = logits.log_softmax(2)

            # CTC safety: input_lengths must >= target_lengths
            valid = input_lengths >= target_lengths
            if not valid.all():
                nan_events += 1
                log_file.write(f"[WARN] CTC length violation at epoch {epoch} step {step}\n")
                continue

            loss = criterion(log_probs, targets, input_lengths, target_lengths)

            if not torch.isfinite(loss):
                nan_events += 1
                log_file.write(f"[WARN] NaN/Inf loss at epoch {epoch} step {step}\n")
                optimizer.zero_grad()
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += loss.item()

        avg_train = total_loss / max(len(train_dl), 1)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets, target_lengths in val_dl:
                images = images.to(device)
                targets = targets.to(device)
                target_lengths = target_lengths.to(device)
                logits = model(images)
                T_len = logits.size(0)
                B = logits.size(1)
                input_lengths = torch.full((B,), T_len, dtype=torch.long, device=device)
                log_probs = logits.log_softmax(2)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)
                if torch.isfinite(loss):
                    val_loss += loss.item()
        avg_val = val_loss / max(len(val_dl), 1)

        msg = f"Epoch {epoch}/{epochs} | Train: {avg_train:.4f} | Val: {avg_val:.4f} | NaN: {nan_events}"
        print(msg)
        log_file.write(msg + "\n")

        ckpt_freq = cfg.get("checkpoint_frequency", 5)
        if epoch % ckpt_freq == 0 or epoch == epochs:
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                         "optimizer_state_dict": optimizer.state_dict(),
                         "train_loss": avg_train, "val_loss": avg_val},
                        os.path.join(ckpt_dir, f"epoch_{epoch}.pt"))

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                         "vocab": vocab, "nclass": nclass, "config": cfg},
                        os.path.join(best_dir, "best_model.pt"))
            log_file.write(f"Best model saved at epoch {epoch}\n")

    log_file.write(f"Training complete. NaN/Inf events: {nan_events}\n")
    log_file.close()
    print("CRNN+CTC training complete.")

if __name__ == "__main__":
    main()
