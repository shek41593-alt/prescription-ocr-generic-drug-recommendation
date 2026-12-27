import sys
import os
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
    print("============================================================")
    print("TROCR PRESCRIPTION OCR - DEMO")
    print("============================================================")
    
    if not os.path.exists("e:/Trocr/best"):
        print("Error: Fine-tuned model not found in e:/Trocr/best.")
        sys.exit(1)
        
    print("Loading BEST MODEL...")
    processor = TrOCRProcessor.from_pretrained("e:/Trocr/best")
    model = VisionEncoderDecoderModel.from_pretrained("e:/Trocr/best")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    print("Model loaded successfully.\n")
    
    while True:
        path = input("Enter image path (or 'q' to quit): ").strip()
        if path.lower() == 'q':
            break
        if not os.path.exists(path):
            print("File not found. Please try again.")
            continue
            
        try:
            img = aspect_padding(path)
            pixel_values = processor(images=img, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                generated_ids = model.generate(pixel_values)
                text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                
            print("\n" + "-"*40)
            print("Recognized Text:")
            print("\n>>>", text, "<<<\n")
            print("-"*40 + "\n")
        except Exception as e:
            print(f"Error analyzing image: {e}")

if __name__ == "__main__":
    main()
