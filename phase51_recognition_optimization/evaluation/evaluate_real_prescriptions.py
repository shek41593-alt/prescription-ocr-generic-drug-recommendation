"""
Phase 51 Real Prescription & Optimization Benchmark Script
Evaluates Yenepoya prescription (prescription_03.jpg) with Phase 51 modules.
Measures latency breakdown, selective OCR routing efficiency, candidate evidence, and safety decisions.
"""
import sys
import os
import json
import time

sys.path.insert(0, "e:/Trocr")
from phase45_region_first.application.pipeline import PrescriptionPipeline

def run_evaluation():
    print("=" * 80)
    print("PHASE 51 REAL PRESCRIPTION EVALUATION BENCHMARK")
    print("=" * 80)

    pipeline = PrescriptionPipeline()

    test_cases = [
        {"name": "prescription_03.jpg (Yenepoya Prescription)", "path": "test_images/prescription_03.jpg"},
        {"name": "prescription_01.jpg", "path": "test_images/prescription_01.jpg"}
    ]

    results = {}

    for tc in test_cases:
        p_name = tc["name"]
        p_path = tc["path"]
        print(f"\n[EVAL] Running {p_name} ({p_path})...")

        if not os.path.exists(p_path):
            print(f"⚠️ Warning: File {p_path} not found. Skipping.")
            continue

        t0 = time.time()
        res = pipeline.process_prescription(image_path=p_path)
        t_total = time.time() - t0

        perf = res.get("performance", {})
        stage_latencies = perf.get("stage_latencies_ms", {})

        print(f"✓ {p_name} Execution Complete in {round(t_total, 3)} seconds!")
        print(f"  - Total Regions: {res.get('region_results', {}).get('total_regions_detected', 0)}")
        print(f"  - Extracted Medicines: {len(res.get('medicines', []))}")
        print(f"  - Stage Latencies (ms): {stage_latencies}")

        results[p_name] = {
            "case_id": res.get("case_id"),
            "image_path": p_path,
            "total_latency_seconds": round(t_total, 3),
            "stage_latencies_ms": stage_latencies,
            "region_breakdown": res.get("region_results", {}).get("breakdown", {}),
            "medicines": res.get("medicines", []),
            "safety": res.get("safety", {})
        }

    # Save benchmark evaluation results
    eval_dir = "phase51_recognition_optimization/evaluation"
    os.makedirs(eval_dir, exist_ok=True)
    with open(os.path.join(eval_dir, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n[EVAL] Real prescription evaluation saved to phase51_recognition_optimization/evaluation/benchmark_results.json")
    return results

if __name__ == "__main__":
    run_evaluation()
