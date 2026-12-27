"""Phase 35 — TrOCR Test Evaluation (run AFTER training is frozen)"""
import os, sys, csv, argparse
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.common_utils import load_manifest, resolve_image_path, compute_cer, compute_wer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/trocr/best")
    parser.add_argument("--test_manifest", default="data/test_manifest.csv")
    parser.add_argument("--data_root", default=".")
    parser.add_argument("--output", default="outputs/trocr/test_predictions.csv")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = TrOCRProcessor.from_pretrained(args.checkpoint)
    model = VisionEncoderDecoderModel.from_pretrained(args.checkpoint).to(device)
    model.eval()

    test = load_manifest(args.test_manifest)
    print(f"Evaluating {len(test)} test samples...")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    results = []
    for rec in test:
        img_path = resolve_image_path(rec["image_path"], args.data_root)
        try:
            image = Image.open(img_path).convert("RGB")
        except:
            image = Image.new("RGB", (384, 384), (255, 255, 255))
        pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            generated_ids = model.generate(pixel_values, max_length=512)
        prediction = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        gt = rec.get("transcription", "")
        results.append({
            "sample_id": rec["sample_id"],
            "ground_truth": gt,
            "prediction": prediction,
            "model": "TrOCR-Base-Handwritten",
            "exact_match": int(prediction.strip() == gt.strip()),
            "CER": round(compute_cer(prediction, gt), 4),
            "WER": round(compute_wer(prediction, gt), 4)
        })

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    # Summary
    exact = sum(r["exact_match"] for r in results) / len(results) * 100
    avg_cer = sum(r["CER"] for r in results) / len(results)
    avg_wer = sum(r["WER"] for r in results) / len(results)
    print(f"Exact Match: {exact:.2f}%")
    print(f"Avg CER: {avg_cer:.4f}")
    print(f"Avg WER: {avg_wer:.4f}")
    print(f"Results saved to {args.output}")

if __name__ == "__main__":
    main()
