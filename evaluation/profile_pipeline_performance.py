"""
Phase 57 Pipeline Stage Latency Profiler
Measures latency across cold-start vs warm execution for each processing stage:
- Image Loading & Preprocessing
- Region Detection & Line Cropping
- TrOCR Transformer Inference
- PaddleOCR Inference
- Lexicon-Aware Fusion
- Gemini Contextual Analysis
- 253k KB Retrieval & Safety Gates
"""
import sys
import os
import time

sys.path.insert(0, "e:/Trocr")

from phase45_region_first.application.pipeline import PrescriptionPipeline

def profile_performance():
    print("=" * 70)
    print("PHASE 57 CPU PERFORMANCE PROFILING REPORT")
    print("=" * 70)

    # 1. Cold-Start Initialization Latency
    t0 = time.time()
    pipeline = PrescriptionPipeline()
    cold_init_ms = round((time.time() - t0) * 1000, 2)
    print(f"1. Model Singleton Cold-Start Load Time: {cold_init_ms} ms")

    test_images = ["test_images/prescription_01.jpg", "test_images/prescription_05.jpg"]
    
    for idx, img_path in enumerate(test_images, 1):
        if not os.path.exists(img_path):
            continue
        print(f"\n2.{idx} Profiling Image: '{img_path}'")
        print("-" * 50)

        # Warm Run 1
        t_start = time.time()
        res = pipeline.process_prescription(image_path=img_path)
        total_time_s = round(time.time() - t_start, 2)

        stage_lat = res.get("pipeline_details", {}).get("stage_latencies_ms", {})
        print(f"   [Total End-to-End Latency]:        {total_time_s} s ({total_time_s*1000:.1f} ms)")
        print(f"   - Region Detection & Crop:          {stage_lat.get('region_detection_crop_ms', 0)} ms")
        print(f"   - Region & Line OCR Inference:      {stage_lat.get('region_ocr_ms', 0)} ms")
        print(f"   - Line Reconstruction & Context:    {stage_lat.get('line_reconstruction_context_ms', 0)} ms")
        print(f"   - Partial Handling & Line Split:    {stage_lat.get('partial_and_split_ms', 0)} ms")
        print(f"   - Medicine Retrieval & Safety Gate: {stage_lat.get('medicine_retrieval_safety_ms', 0)} ms")
        print(f"   - Total Stage Latency Sum:          {stage_lat.get('total_pipeline_ms', 0)} ms")

    print("=" * 70)

if __name__ == "__main__":
    profile_performance()
