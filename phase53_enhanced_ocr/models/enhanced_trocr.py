"""
Phase 53 Enhanced TrOCR Adapter with Image Preprocessing, Beam Search, and Lexicon Spell-Correction
"""
import os
import cv2
import numpy as np
from typing import Dict, Any
from PIL import Image

from phase45_region_first.models.base_adapter import BaseModelAdapter
from phase53_enhanced_ocr.preprocessing.crop_preprocessor import CropPreprocessor
from phase53_enhanced_ocr.lexicon.medical_lexicon_postprocessor import MedicalLexiconPostProcessor

class EnhancedTrOCRAdapter(BaseModelAdapter):
    def __init__(self, checkpoint_path: str = "e:/Trocr/best", num_beams: int = 2):
        super().__init__("EnhancedTrOCR", checkpoint_path)
        self.num_beams = num_beams
        self.processor = None
        self.model = None
        self.preprocessor = CropPreprocessor(clip_limit=2.0, padding_px=12)
        self.lexicon_corrector = MedicalLexiconPostProcessor()

    def load(self) -> bool:
        if not os.path.exists(self.checkpoint_path):
            self.status = "BLOCKED"
            return False
            
        try:
            os.environ["TQDM_DISABLE"] = "1"
            os.environ["TRANSFORMERS_VERBOSITY"] = "error"
            import warnings
            warnings.filterwarnings("ignore")

            import torch
            import transformers
            transformers.logging.set_verbosity_error()

            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            self.processor = TrOCRProcessor.from_pretrained(self.checkpoint_path)
            self.model = VisionEncoderDecoderModel.from_pretrained(self.checkpoint_path)
            self.model.eval()
            self.status = "READY"
            return True
        except Exception:
            self.status = "BLOCKED"
            return False

    def predict(self, image_input: Any) -> Dict[str, Any]:
        if self.status != "READY":
            return self.normalize_output("", 0.0)

        try:
            import torch

            # 1. Preprocess crop image (Contrast enhancement + padding + ratio scaling)
            if isinstance(image_input, np.ndarray):
                enhanced_np = self.preprocessor.enhance_crop(image_input, target_height=96)
                image = Image.fromarray(enhanced_np)
            elif isinstance(image_input, str):
                img_np = cv2.imread(image_input)
                if img_np is not None:
                    enhanced_np = self.preprocessor.enhance_crop(img_np, target_height=96)
                    image = Image.fromarray(enhanced_np)
                else:
                    image = Image.open(image_input).convert("RGB")
            else:
                image = image_input

            # 2. Extract pixel values for TrOCR Vision Encoder
            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
            
            # 3. Execute Beam Search Generation
            with torch.no_grad():
                generated_ids = self.model.generate(
                    pixel_values, 
                    max_new_tokens=32,
                    num_beams=self.num_beams,
                    length_penalty=1.0,
                    early_stopping=True,
                    no_repeat_ngram_size=3
                )

            raw_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            # 4. Lexicon-guided post-processing & OCR spell correction
            lex_res = self.lexicon_corrector.correct_ocr_text(raw_text)
            final_text = lex_res["corrected_text"]
            
            conf = 0.92 if lex_res["lexicon_match_count"] > 0 else 0.88
            return self.normalize_output(final_text, confidence=conf)
            
        except Exception as e:
            return self.normalize_output("", 0.0)
