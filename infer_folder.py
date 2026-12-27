import argparse
import os
import glob
import pandas as pd
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image, ImageOps

def aspect_padding(image_path, size=384):
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    delta_w = size - img.width
    delta_h = size - img.height
    padding = (delta_w//2, delta_h//2, delta_w-(delta_w//2), delta_h-(delta_h//2))
    return ImageOps.expand(img, padding, fill="white")

def main():
    parser = argparse.ArgumentParser(description="TrOCR Folder Inference")
    parser.add_argument("--folder", required=True, help="Path to folder containing images")
    parser.add_argument("--output", default="e:/Trocr/results/inference_results.csv", help="Output CSV path")
    args = parser.parse_args()

    processor = TrOCRProcessor.from_pretrained("e:/Trocr/best")
    model = VisionEncoderDecoderModel.from_pretrained("e:/Trocr/best")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    image_paths = []
    for ext in ('*.png', '*.jpg', '*.jpeg'):
        image_paths.extend(glob.glob(os.path.join(args.folder, ext)))
    
    results = []
    for path in image_paths:
        try:
            img = aspect_padding(path)
            pixel_values = processor(images=img, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                generated_ids = model.generate(pixel_values)
                text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            results.append({"image_path": path, "prediction": text})
            print(f"Processed: {os.path.basename(path)}")
        except Exception as e:
            print(f"Error processing {path}: {e}")
            
    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nSaved {len(results)} predictions to {args.output}")

if __name__ == "__main__":
    main()
