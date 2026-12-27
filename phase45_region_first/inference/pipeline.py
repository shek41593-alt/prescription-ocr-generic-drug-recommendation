"""
Updated Phase 45 Pipeline Entry Point with 4-Class Region Routing:
FULL PRESCRIPTION
      ↓
REGION DETECTION
      ↓
TEXT TYPE CLASSIFIER (HANDWRITTEN, MIXED, OTHER, PRINTED)
      ↓
 ┌────────────┬───────────┬──────────┬──────────┐
 ↓            ↓           ↓          ↓
HANDWRITTEN  MIXED       PRINTED    OTHER
 ↓            ↓           ↓          ↓
TrOCR        segment      Paddle     ignore/
CRNN         further      OCR        review
Paddle
 ↓
OCR FUSION
"""
import os
import sys
import json
import argparse
import logging
from typing import Dict, Any

sys.path.insert(0, "e:/Trocr")

from phase45_region_first.preprocessing.preprocessor import apply_preprocessing
from phase45_region_first.region_detection.region_detector import RegionDetector, crop_region_with_provenance
from phase45_region_first.region_detection.visualizer import draw_region_overlay
from phase45_region_first.region_detection.text_type_classifier import TextTypeClassifier
from phase45_region_first.region_detection.mixed_processor import MixedRegionProcessor

from phase45_region_first.models.trocr.trocr_adapter import TrOCRAdapter
from phase45_region_first.models.paddleocr.paddle_adapter import PaddleOCRAdapter
from phase45_region_first.models.crnn.crnn_adapter import CRNNAdapter
from phase45_region_first.models.donut.donut_adapter import DonutAdapter
from phase45_region_first.models.glm.glm_adapter import GLMAdapter

from phase45_region_first.fusion.model_fusion import RegionOCRAdapterFusion
from phase45_region_first.medicine.retriever import MedicineRetriever
from phase45_region_first.validation.safety_gate import SafetyGate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Phase45RoutedPipeline")

class Phase45Pipeline:
    def __init__(self):
        logger.info("Initializing Phase 45 4-Class Routed Region-First Pipeline...")
        self.detector = RegionDetector()
        self.classifier = TextTypeClassifier()
        self.mixed_processor = MixedRegionProcessor()
        self.fusion = RegionOCRAdapterFusion()
        self.retriever = MedicineRetriever()
        self.safety_gate = SafetyGate()

        # Initialize 5 Model Adapters
        self.models = [
            TrOCRAdapter(),
            PaddleOCRAdapter(),
            CRNNAdapter(),
            DonutAdapter(),
            GLMAdapter()
        ]

        logger.info("Loading model adapter checkpoints...")
        for m in self.models:
            loaded = m.load()
            logger.info(f" Model [{m.model_name}] Status: {m.status}")

    def process_prescription(self, image_path: str, output_dir: str = "phase45_region_first/data/output") -> Dict[str, Any]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Input image not found: {image_path}")

        os.makedirs(output_dir, exist_ok=True)
        doc_id = os.path.splitext(os.path.basename(image_path))[0]
        
        # Step 1: Preprocessing
        prep_image = apply_preprocessing(image_path, variant="enhanced", output_dir=os.path.join(output_dir, "preprocessing"))

        # Step 2: Region Detection
        doc_schema = self.detector.detect_regions(prep_image, doc_id=doc_id)
        
        # Step 3: Classify each region using 4-class TextTypeClassifier
        crop_dir = os.path.join(output_dir, "region_crops")
        
        extracted_medicines = []
        routed_summary = {"HANDWRITTEN": 0, "MIXED": 0, "PRINTED": 0, "OTHER": 0}

        for reg in doc_schema.regions:
            crop_meta = crop_region_with_provenance(prep_image, reg, crop_dir)
            crop_path = crop_meta["crop_path"]
            
            # Classify Crop
            clf_res = self.classifier.predict(crop_path)
            reg_cls = clf_res["class"]
            reg.region_type = reg_cls
            routed_summary[reg_cls] += 1

            # Routing Policy
            if reg_cls == "HANDWRITTEN":
                # Handwritten -> TrOCR + Paddle + CRNN Fan-Out
                model_outputs = []
                for m in self.models:
                    if m.status == "READY":
                        res = m.predict(crop_path)
                        model_outputs.append(res)
                    else:
                        model_outputs.append(m.normalize_output("", 0.0))

                fused = self.fusion.fuse_predictions(model_outputs)
                if fused["candidate"]:
                    med_res = self.retriever.retrieve(fused["candidate"])
                    safety_res = self.safety_gate.validate(fused, med_res)
                    extracted_medicines.append({
                        "region_id": reg.region_id,
                        "routing_class": "HANDWRITTEN",
                        "raw_fused_ocr": fused["candidate"],
                        "medicine_details": med_res,
                        "safety_validation": safety_res
                    })

            elif reg_cls == "MIXED":
                # Mixed -> Second-stage sub-segmentation
                mixed_res = self.mixed_processor.process_mixed_region(crop_path)
                if mixed_res["status"] == "MIXED_REVIEW_REQUIRED":
                    extracted_medicines.append({
                        "region_id": reg.region_id,
                        "routing_class": "MIXED",
                        "status": "MIXED_REVIEW_REQUIRED",
                        "note": "Subregion separation insufficient; flagged for human review."
                    })

            elif reg_cls == "PRINTED":
                # Printed -> PaddleOCR engine
                paddle_m = next((m for m in self.models if m.model_name == "PaddleOCR"), None)
                if paddle_m and paddle_m.status == "READY":
                    out = paddle_m.predict(crop_path)
                    if out["text"]:
                        extracted_medicines.append({
                            "region_id": reg.region_id,
                            "routing_class": "PRINTED",
                            "raw_ocr": out["text"],
                            "confidence": out["confidence"]
                        })

            elif reg_cls == "OTHER":
                # Ignore / auxiliary
                pass

        # Save visualization overlay
        overlay_path = os.path.join(output_dir, f"{doc_id}_regions.png")
        draw_region_overlay(prep_image, doc_schema, overlay_path)

        final_json = {
            "document_id": doc_id,
            "original_image": image_path,
            "region_overlay_image": overlay_path,
            "total_regions_detected": len(doc_schema.regions),
            "region_routing_breakdown": routed_summary,
            "extracted_items": extracted_medicines,
            "cost_layer": "PRICE_DATA_UNAVAILABLE",
            "pharmacy_layer": "PHARMACY_DATA_UNAVAILABLE"
        }

        json_out_path = os.path.join(output_dir, f"{doc_id}_prescription.json")
        with open(json_out_path, "w") as f:
            json.dump(final_json, f, indent=2)

        logger.info(f"Routed Pipeline complete. Outputs written to {output_dir}")
        return final_json

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 45 Routed Prescription OCR Pipeline")
    parser.add_argument("--image", type=str, required=True, help="Path to prescription image")
    args = parser.parse_args()

    pipeline = Phase45Pipeline()
    result = pipeline.process_prescription(args.image)
    print(json.dumps(result, indent=2))
