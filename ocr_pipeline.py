import torch
import re
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from preprocessing import aspect_padding

class OCRPipeline:
    def __init__(self, model_path="e:/Trocr/best"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = TrOCRProcessor.from_pretrained(model_path)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        
    def clean_repetition(self, text):
        words = text.split()
        if not words:
            return text
            
        word_counts = {}
        for w in words:
            word_counts[w] = word_counts.get(w, 0) + 1
            
        for w, c in word_counts.items():
            if c >= 3 and c > len(words) / 2:
                words = [w]
                break
                
        cleaned = []
        for w in words:
            if not cleaned or cleaned[-1].lower() != w.lower():
                cleaned.append(w)
                
        return " ".join(cleaned)
        
    def process_regions(self, regions_pil):
        results = []
        for img in regions_pil:
            padded_img = aspect_padding(img)
            pixel_values = self.processor(images=padded_img, return_tensors="pt").pixel_values.to(self.device)
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    pixel_values, 
                    max_length=64,
                    early_stopping=True,
                    no_repeat_ngram_size=3
                )
                text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
                
            clean_text = self.clean_repetition(text)
            results.append({
                "raw_ocr": text,
                "clean_ocr": clean_text
            })
        return results
