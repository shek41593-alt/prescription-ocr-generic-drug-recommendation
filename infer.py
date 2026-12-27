import argparse
import sys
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
    parser = argparse.ArgumentParser(description="TrOCR Inference")
    parser.add_argument("--image", required=True, help="Path to prescription image")
    args = parser.parse_args()

    processor = TrOCRProcessor.from_pretrained("e:/Trocr/best")
    model = VisionEncoderDecoderModel.from_pretrained("e:/Trocr/best")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    img = aspect_padding(args.image)
    pixel_values = processor(images=img, return_tensors="pt").pixel_values.to(device)

    with torch.no_grad():
        generated_ids = model.generate(pixel_values)
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    print("="*60)
    print("TROCR PRESCRIPTION OCR")
    print("="*60)
    print(f"Image:\n{args.image}")
    print(f"\nPrediction:\n{text}")
    print("="*60)

if __name__ == "__main__":
    main()
