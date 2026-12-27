"""Phase 35 — CRNN+CTC Test Evaluation (run AFTER training is frozen)"""
import os, sys, csv, argparse
import torch
from PIL import Image
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.common_utils import load_manifest, resolve_image_path, compute_cer, compute_wer

def greedy_decode(logits, vocab):
    """CTC greedy decoding."""
    preds = logits.argmax(2).squeeze(1).cpu().numpy()  # (T,)
    result = []
    prev = 0
    for p in preds:
        if p != 0 and p != prev:
            if p - 1 < len(vocab):
                result.append(vocab[p - 1])
        prev = p
    return "".join(result)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/crnn_ctc/best/best_model.pt")
    parser.add_argument("--test_manifest", default="data/test_manifest.csv")
    parser.add_argument("--data_root", default=".")
    parser.add_argument("--output", default="outputs/crnn_ctc/test_predictions.csv")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    vocab = ckpt["vocab"]
    nclass = ckpt["nclass"]
    cfg = ckpt["config"]

    from scripts.train_crnn_ctc import CRNN
    model = CRNN(cfg.get("image_height", 32), 1, nclass,
                 cfg.get("rnn_hidden_size", 256),
                 cfg.get("rnn_layers", 2),
                 cfg.get("bidirectional", True)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    transform = T.Compose([
        T.Resize((cfg.get("image_height", 32), cfg.get("image_width", 384))),
        T.Grayscale(), T.ToTensor(), T.Normalize((0.5,), (0.5,))
    ])

    test = load_manifest(args.test_manifest)
    print(f"Evaluating {len(test)} test samples...")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    results = []
    for rec in test:
        img_path = resolve_image_path(rec["image_path"], args.data_root)
        try:
            img = Image.open(img_path).convert("RGB")
        except:
            img = Image.new("RGB", (384, 32), (255, 255, 255))
        img_t = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(img_t)
        prediction = greedy_decode(logits, vocab)
        gt = rec.get("transcription", "")
        results.append({
            "sample_id": rec["sample_id"],
            "ground_truth": gt,
            "prediction": prediction,
            "model": "CRNN_CTC",
            "exact_match": int(prediction.strip() == gt.strip()),
            "CER": round(compute_cer(prediction, gt), 4),
            "WER": round(compute_wer(prediction, gt), 4)
        })

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    exact = sum(r["exact_match"] for r in results) / len(results) * 100
    avg_cer = sum(r["CER"] for r in results) / len(results)
    avg_wer = sum(r["WER"] for r in results) / len(results)
    print(f"Exact Match: {exact:.2f}%")
    print(f"Avg CER: {avg_cer:.4f}")
    print(f"Avg WER: {avg_wer:.4f}")
    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
