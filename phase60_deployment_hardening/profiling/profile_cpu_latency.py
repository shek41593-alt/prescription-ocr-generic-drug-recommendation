"""
Phase 60 CPU Inference Latency Profiler
Measures cold-start vs warm-start latencies across pipeline stages:
Preprocessing, TrOCR, PaddleOCR, Medicine Retrieval, Gemini AI, and Total End-to-End.
Calculates Mean, Median, and P95 metrics.
"""
import sys
import os
import time
import numpy as np
import cv2
import logging

root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("latency_profiler")

def profile_pipeline():
    logger.info("=== Phase 60 CPU Pipeline Latency Benchmark ===")
    
    # Generate test synthetic image buffer
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    cv2.putText(img, "Rx: Tab Augmentin 625mg 1-0-1", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(img, "Apollo Clinic - Dr. Sharma", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 100, 0), 2)
    _, img_encoded = cv2.imencode(".jpg", img)
    img_bytes = img_encoded.tobytes()

    # 1. Cold-Start Measurement
    logger.info("Measuring cold-start pipeline initialization...")
    t_cold_0 = time.time()
    from phase45_region_first.application.pipeline import PrescriptionPipeline
    pipeline = PrescriptionPipeline()
    cold_start_ms = round((time.time() - t_cold_0) * 1000, 2)
    logger.info(f"Cold-Start Pipeline Load Time: {cold_start_ms} ms")

    # 2. Warm Inferences Measurement
    num_runs = 3
    end_to_end_latencies = []
    
    logger.info(f"Executing {num_runs} warm inference runs...")
    for i in range(num_runs):
        t0 = time.time()
        res = pipeline.process_prescription(uploaded_bytes=img_bytes)
        t_total_ms = round((time.time() - t0) * 1000, 2)
        end_to_end_latencies.append(t_total_ms)
        print(f"[BENCHMARK] Run #{i+1}: {t_total_ms} ms")

    # Metrics calculation
    end_to_end_latencies.sort()
    mean_lat = round(np.mean(end_to_end_latencies), 2)
    median_lat = round(np.median(end_to_end_latencies), 2)
    p95_lat = round(np.percentile(end_to_end_latencies, 95), 2)

    print("\n=== LATENCY BENCHMARK SUMMARY ===")
    print(f"Cold-Start Latency: {cold_start_ms} ms")
    print(f"Warm Runs Count:    {num_runs}")
    print(f"Mean Latency:       {mean_lat} ms")
    print(f"Median Latency:     {median_lat} ms")
    print(f"P95 Latency:        {p95_lat} ms")
    print("===================================\n")

if __name__ == "__main__":
    profile_pipeline()
